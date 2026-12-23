// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.
//
/*!
 * \file
 * \brief Coupled two-phase pore-network problem for discrete gas bubbles.
 *
 * \details Defines boundary conditions and sources, stores bubble-derived
 * throat corrections, and collects the gas, flux, and event statistics used
 * by the simulation and campaign output.
 */
#ifndef DUMUX_HYBRID_PNM_PROBLEM_HH_KRS
#define DUMUX_HYBRID_PNM_PROBLEM_HH_KRS

#include <dumux/common/boundarytypes.hh>
#include <dumux/common/parameters.hh>
#include <dumux/porenetwork/2p/model.hh>
#include <dumux/porousmediumflow/problem.hh>

#include <algorithm>

namespace Dumux {

template <class TypeTag>
class DrainageProblem : public PorousMediumFlowProblem<TypeTag>
{
    using ParentType = PorousMediumFlowProblem<TypeTag>;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using PrimaryVariables = GetPropType<TypeTag, Properties::PrimaryVariables>;
    using BoundaryTypes = Dumux::BoundaryTypes<GetPropType<TypeTag, Properties::ModelTraits>::numEq()>;
    using ElementVolumeVariables = typename GetPropType<TypeTag, Properties::GridVolumeVariables>::LocalView;
    using FVElementGeometry = typename GetPropType<TypeTag, Properties::GridGeometry>::LocalView;
    using SubControlVolume = typename FVElementGeometry::SubControlVolume;
    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    using GridView = typename GridGeometry::GridView;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;
    using GridVariables = GetPropType<TypeTag, Properties::GridVariables>;

    using GlobalPosition = Dune::FieldVector<Scalar, GridView::dimensionworld>;
    using GravityVector  = Dune::FieldVector<Scalar, GridView::dimensionworld>;

    // copy some indices for convenience
    using Indices = typename GetPropType<TypeTag, Properties::ModelTraits>::Indices;

    enum {
        pwIdx = Indices::pressureIdx,
        snIdx = Indices::saturationIdx,
        wPhaseIdx = FluidSystem::phase0Idx,
        nPhaseIdx = FluidSystem::phase1Idx,

#if !ISOTHERMAL
        temperatureIdx = Indices::temperatureIdx,
        energyEqIdx = Indices::energyEqIdx,
#endif
    };

    using Element = typename GridView::template Codim<0>::Entity;
    using Vertex = typename GridView::template Codim<GridView::dimension>::Entity;

public:
    template<class SpatialParams>
    DrainageProblem(std::shared_ptr<const GridGeometry> gridGeometry, std::shared_ptr<SpatialParams> spatialParams)
    : ParentType(gridGeometry, spatialParams)
    {
        vtpOutputFrequency_ = getParam<int>("Problem.VtpOutputFrequency");
        pressureGradient_ = getParam<Scalar>("Problem.PressureGradient");
        oxygenFlux_ = getParam<Scalar>("Problem.OxygenFlux"); // [kg/m²s]
        clSurfaceArea_ = getParam<Scalar>("Problem.ClSurfaceArea"); // [m²]
        bubbleSource_ = getParam<bool>("Problem.BubbleSource");
        debugOutput_ = getParam<bool>("Particles.DebugOutput", false);

        // Count how many SCVs belong to bottom boundary pores
        bottomScvCount_ = 0;
        bottomScvVolume_ = 0;
        const auto& gv = gridGeometry->gridView();
        // Loop over all elements
        for (const auto& element : elements(gv))
        {
            auto fvGeometry = localView(*gridGeometry).bind(element);

            // Loop over SCVs of this element
            for (const auto& scv : scvs(fvGeometry))
            {
                if (isBottomBoundaryPore_(scv))
                {
                    bottomScvCount_++;
                    bottomScvVolume_ += scv.volume();
                }

            }
        }

        if (oxygenFlux_ == 0.0)
            scvSourceTerm_ = 0.0;
        else
        {
            if (bottomScvCount_ == 0)
                DUNE_THROW(Dune::InvalidStateException, "No bottom boundary SCVs found (label 4), cannot distribute source.");

            scvSourceTerm_ = oxygenFlux_ * clSurfaceArea_ / bottomScvVolume_; // kg/m^3s
            totalSourceTerm_ = oxygenFlux_ * clSurfaceArea_;
        }

        // --- compute per-pore "best aligned" throat with gravity ---
        buildThroatRanking_(*gridGeometry);

        // initialize storage vectors used for passing info from particle tracker
        const auto numElements = gridGeometry->gridView().size(0);
        bubbleGasSource_.assign(numElements, {0.0, 0.0});
        bubbleLiquidSource_.assign(numElements, {0.0, 0.0});
        bubbleInjectedGasMass_.assign(numElements, {0.0, 0.0});
        bubbleVolumeInSCV_.assign(numElements, {0.0, 0.0});
        prevBubbleVolumeInSCV_.assign(numElements, {0.0, 0.0});
        bubbleVolumeMovedInThroat_.assign(numElements, 0.0);
        bubblesInThroatCached_.assign(numElements, false);
        viscousPressureDropInThroatCached_.assign(numElements, 0.0);
        conductanceRatioInThroatCached_.assign(numElements, 1.0);

        // get domain height
        Scalar zMin = std::numeric_limits<Scalar>::max();
        Scalar zMax = std::numeric_limits<Scalar>::lowest();

        for (const auto& vertex : vertices(gv))
        {
            const auto x = vertex.geometry().center();
            zMin = std::min(zMin, x[2]);
            zMax = std::max(zMax, x[2]);
        }

        const Scalar domainHeight = zMax - zMin;

        // Calculate hydrostatic pressure for bottom pores.
        GlobalPosition x(0.0);
        const GravityVector& g = this->spatialParams().gravity(x);
        const Scalar rhoW = getParam<Scalar>("1.Component.LiquidDensity");
        const Scalar gMag = -this->spatialParams().gravity(GlobalPosition(0.0))[2];
        hydrostaticPressure_ = rhoW * gMag * domainHeight;

        if (Dune::MPIHelper::instance().rank() == 0)
        {
            std::cout << "\n[Problem] EnableGravity = " << std::boolalpha 
                        << getParam<bool>("Problem.EnableGravity", false) << "\n";
            std::cout << "Gravity at x = " << x << " : " << g << " [m/s^2]\n";
            std::cout << "bottomScvCount_ = " << bottomScvCount_ << "[-]\n";
            std::cout << "oxygenFlux_     = " << oxygenFlux_ << "[kg/m^2s]\n";
            std::cout << "clSurfaceArea_  = " << clSurfaceArea_ << "[m^2]\n";
            std::cout << "totalSourceTerm_  = " << totalSourceTerm_ << " [kg/s], or " 
                      << totalSourceTerm_/getParam<Scalar>("2.Component.GasDensity") << " [m^3/s] \n";
            std::cout << "scvSourceTerm_  = " << scvSourceTerm_ << " [kg/m^3s]\n";
        }
    }

    bool shouldWriteOutput(const int timeStepIndex, const GridVariables& gridVariables) const // can remove?
    {
        if (vtpOutputFrequency_ < 0)
            return true;

        if (vtpOutputFrequency_ == 0)
            return (timeStepIndex == 0 || gridVariables.gridFluxVarsCache().invasionState().hasChanged());
        else
            return (timeStepIndex % vtpOutputFrequency_ == 0 || gridVariables.gridFluxVarsCache().invasionState().hasChanged());
    }

     /*!
     * \name Boundary conditions
     */
    // \{
    //! Specifies which kind of boundary condition should be used for
    //! which equation for a finite volume on the boundary.
    BoundaryTypes boundaryTypes(const Element& element, const SubControlVolume& scv) const
    {
        BoundaryTypes bcTypes;
        // If a global phase pressure difference (pn,inlet - pw,outlet) with fixed saturations is specified, use a Dirichlet BC here
        if (isTopBoundaryPore_(scv) )
            bcTypes.setAllDirichlet();
        else if (isBottomBoundaryPore_(scv) && pressureGradient_ != 0.0)
        {
            bcTypes.setDirichlet(pwIdx);   // pressure fixed
            bcTypes.setNeumann(snIdx);     // saturation/source free to evolve
        }
        else 
            bcTypes.setAllNeumann();

#if !ISOTHERMAL
        bcTypes.setDirichlet(temperatureIdx);
#endif
        return bcTypes;
    }

    // The following function specifies the __values on Dirichlet boundaries__ (pressures).
    // We set 0 Pa at the outlet and a value based on the given pressure gradient
    // and the length of the domain at the inlet.
     PrimaryVariables dirichlet(const Element& element,
                                const SubControlVolume& scv) const
     {
        PrimaryVariables values(0.0);

        if (isTopBoundaryPore_(scv))
        {
            values[pwIdx] = 0.0;
            values[snIdx] = 0.0;
        }
        else if (isBottomBoundaryPore_(scv) && pressureGradient_ != 0.0)
        {
            values[pwIdx] = pressureGradient_ + hydrostaticPressure_;
        }
        return values;
    }

    // \}

    //! Evaluate the source term for all phases within a given sub-control-volume.
    PrimaryVariables source(const Element& element,
                            const FVElementGeometry& fvGeometry,
                            const ElementVolumeVariables& elemVolVars,
                            const SubControlVolume& scv) const
    {
        PrimaryVariables values(0.0);

        // Ordinary source term
        if (!bubbleSource_)
        {
            if (isBottomBoundaryPore_(scv)) {
                Scalar poreSource = scvSourceTerm_; // [kg/m³s]
                values[nPhaseIdx] = poreSource;  
                values[wPhaseIdx] = -1.0 * poreSource;  
            }
        }
        // Bubble dissolution source for this pore (internal point source)
        const auto eIdx = this->gridGeometry().elementMapper().index(element);
        const auto localDofIdx = scv.localDofIndex();
        const Scalar sourceGasKg = bubbleGasSource_[eIdx][localDofIdx]; // [kg]
        const Scalar sourceLiqKg = bubbleLiquidSource_[eIdx][localDofIdx]; // [kg]
        if (sourceGasKg != 0.0 || sourceLiqKg != 0.0)
        {
            if (currentDt_ <= 1e-15)
                DUNE_THROW(Dune::InvalidStateException, "currentDt_ way too small.");

            const Scalar poreSourceGas = sourceGasKg / (scv.volume() * currentDt_);
            const Scalar poreSourceLiq = sourceLiqKg / (scv.volume() * currentDt_);
            values[nPhaseIdx] += poreSourceGas;
            values[wPhaseIdx] += poreSourceLiq;
        } 
        return values;
    }

    //! Evaluate the initial value for a control volume.
    PrimaryVariables initial(const Vertex& vertex) const
    {
        PrimaryVariables values(0.0);

        // get global index of pore
        const auto dofIdxGlobal = this->gridGeometry().vertexMapper().index(vertex);
        if (isTopBoundaryPore_(dofIdxGlobal))
        {
            values[pwIdx] = 0.0;
        } 
        else if (isBottomBoundaryPore_(dofIdxGlobal))
        {
            values[pwIdx] = pressureGradient_;
        }
        values[snIdx] = 0.0;
        
#if !ISOTHERMAL
        values[temperatureIdx] = 273.15 + 10;
#endif
        return values;
    }

    // source functions connecting to the particles.hh
    void resetBubbleSources()
    {
        if (debugOutput_)
            std::cout << "Resetting bubble sources.\n";
        iterateGasSource_.clear();
        for (auto& entry : bubbleGasSource_)
            entry = {0.0, 0.0};
        for (auto& entry : bubbleLiquidSource_)
            entry = {0.0, 0.0};
        for (auto& entry : bubbleInjectedGasMass_)
            entry = {0.0, 0.0};
    }

    // These sources belong to the latest successful PNM solve. They survive
    // particle restores within this attempt, including outer-loop replays.
    void recordIterateGasSources()
    {
        iterateGasSource_ = bubbleGasSource_;
    }

    void resetMovedBubbleVolumeInThroat()
    {
        if (debugOutput_)
            std::cout << "Resetting bubble moved volumes.\n";
        for (auto& q : bubbleVolumeMovedInThroat_)
            q = 0.0;
    }

    void addGasMass(std::size_t eIdx, std::size_t localDofIdx, Scalar mGasKg)
    {
        if (eIdx >= bubbleGasSource_.size() || localDofIdx >= 2) return;
        bubbleGasSource_[eIdx][localDofIdx] += mGasKg;
    }

    void addLiquidMass(std::size_t eIdx, std::size_t localDofIdx, Scalar mLiqKg)
    {
        if (eIdx >= bubbleLiquidSource_.size() || localDofIdx >= 2) return;
        bubbleLiquidSource_[eIdx][localDofIdx] += mLiqKg;
    }

    void addBubbleInjectedGasMass(std::size_t eIdx, std::size_t localDofIdx, Scalar mGasKg)
    {
        if (eIdx >= bubbleInjectedGasMass_.size() || localDofIdx >= 2) return;
        bubbleInjectedGasMass_[eIdx][localDofIdx] += mGasKg;
    }

    void setCurrentDt(Scalar dt) { currentDt_ = dt; }
    Scalar currentDt() const { return currentDt_; }

    // network throat functions
    bool initialInvasionState(const Element& element) const { return false; }

    const std::vector<int>& rankedThroatsOfPore(std::size_t poreDofIdx) const { return rankedThroatsOfPore_[poreDofIdx]; }


    void setBubbleThroatState(std::vector<bool> bubblesInThroat, 
                                std::vector<Scalar> viscousPressureDrop,
                                std::vector<Scalar> conductanceRatio)
    {
        if (debugOutput_)
            std::cout << "Setting bubble throat state.\n";
        bubblesInThroatCached_ = std::move(bubblesInThroat);
        viscousPressureDropInThroatCached_ = std::move(viscousPressureDrop);
        conductanceRatioInThroatCached_ = std::move(conductanceRatio);
    }

    bool bubblesInThroat(std::size_t throatIdx) const
    {
        if (throatIdx >= bubblesInThroatCached_.size())
            DUNE_THROW(Dune::InvalidStateException, "bubblesInThroat: throatIdx out of range");
        return bubblesInThroatCached_[throatIdx];
    }

    Scalar viscousPressureDropInThroatCached(std::size_t throatIdx) const
    {
        if (throatIdx >= viscousPressureDropInThroatCached_.size())
            DUNE_THROW(Dune::InvalidStateException, "viscousPressureDropInThroatCached: throatIdx out of range");
        return viscousPressureDropInThroatCached_[throatIdx];
    }

    Scalar conductanceRatioInThroatCached(std::size_t throatIdx) const
    {
        if (throatIdx >= conductanceRatioInThroatCached_.size())
            DUNE_THROW(Dune::InvalidStateException, "conductanceRatioInThroatCached: throatIdx out of range");
        return conductanceRatioInThroatCached_[throatIdx];
    }
    
    // functions for tracking bubble volumes in the network.
    void addBubbleVolume(std::size_t eIdx, std::size_t localDofIdx, Scalar volume)
    {
        if (eIdx >= bubbleVolumeInSCV_.size() || localDofIdx >= 2) return;
        bubbleVolumeInSCV_[eIdx][localDofIdx] += volume;
    }

    void removeBubbleVolume(std::size_t eIdx, std::size_t localDofIdx, Scalar volume)
    {
        if (eIdx >= bubbleVolumeInSCV_.size() || localDofIdx >= 2) return;
        bubbleVolumeInSCV_[eIdx][localDofIdx] -= volume;
    }

    void moveBubbleVolume(std::size_t eIdx, std::size_t fromlocalDofIdx, std::size_t tolocalDofIdx, Scalar volume)
    {
        removeBubbleVolume(eIdx, fromlocalDofIdx, volume);
        addBubbleVolume(eIdx, tolocalDofIdx, volume);

        if (eIdx >= bubbleVolumeMovedInThroat_.size())
            return;

        const auto s0 = localDofIdxS0(eIdx);
        const auto s1 = localDofIdxS1(eIdx);

        // Sign convention: S0 -> S1 is positive
        if (fromlocalDofIdx == s0 && tolocalDofIdx == s1)
            bubbleVolumeMovedInThroat_[eIdx] += volume;
        else if (fromlocalDofIdx == s1 && tolocalDofIdx == s0)
            bubbleVolumeMovedInThroat_[eIdx] -= volume;
        else
            DUNE_THROW(Dune::InvalidStateException, "moveBubbleVolume: invalid local dof indices for throat");
    }

    Scalar bubbleVolumeInSCV(std::size_t eIdx, std::size_t localDofIdx) const
    {
        return bubbleVolumeInSCV_[eIdx][localDofIdx];
    }

    Scalar prevBubbleVolumeInSCV(std::size_t eIdx, std::size_t localDofIdx) const
    {
        return prevBubbleVolumeInSCV_[eIdx][localDofIdx];
    }

    void setPrevBubbleVolume() 
    { 
        if (debugOutput_)
            std::cout << "Setting prev bubble volumes in SCV.\n";
        prevBubbleVolumeInSCV_ = bubbleVolumeInSCV_; 
    }

    Scalar bubbleVolumeInPore(std::size_t poreDofIdx) const
    {
        Scalar bubbleVolume = 0.0;

        auto fvGeometry = localView(this->gridGeometry());
        const auto& gv = this->gridGeometry().gridView();

        for (const auto& element : elements(gv))
        {
            const auto eIdx = this->gridGeometry().elementMapper().index(element);
            fvGeometry.bind(element);

            for (const auto& scv : scvs(fvGeometry))
            {
                if (scv.dofIndex() == poreDofIdx)
                    bubbleVolume += bubbleVolumeInSCV_[eIdx][scv.localDofIndex()];
            }
        }

        return bubbleVolume;
    }

    Scalar bubbleVolumeMovedInThroat(std::size_t eIdx) const
    {
        if (eIdx >= bubbleVolumeMovedInThroat_.size())
            return 0.0;
        return bubbleVolumeMovedInThroat_[eIdx];
    }

    std::size_t localDofIdxS0(std::size_t throatIdx) const { return localDofIdxS0S1OfThroat_[throatIdx][0]; }
    std::size_t localDofIdxS1(std::size_t throatIdx) const { return localDofIdxS0S1OfThroat_[throatIdx][1]; }
    std::size_t poreDofIdxS0(std::size_t throatIdx) const  { return poreDofIdxS0S1OfThroat_[throatIdx][0]; }
    std::size_t poreDofIdxS1(std::size_t throatIdx) const { return poreDofIdxS0S1OfThroat_[throatIdx][1]; }
    
    bool isOutletThroat(std::size_t throatIdx) const { return isOutletThroat_[throatIdx]; }
    bool isInletPore(std::size_t poreDofIdx) const { return this->gridGeometry().poreLabel(poreDofIdx) == 4; }
    
    Scalar gAligned(std::size_t throatIdx) const { return gAligned_[throatIdx]; }
    
    const GlobalPosition& throatX0(std::size_t throatIdx) const { return throatX0_[throatIdx]; }
    const GlobalPosition& throatDirUp(std::size_t throatIdx) const { return throatDirUp_[throatIdx]; }

    struct InletPore
    {
        std::size_t poreDofIdx;
        std::size_t throatIdx;
        std::size_t localDofIdx;
        Scalar throatPosition;
    };

    const std::vector<InletPore>& inletPores() const { return inletPores_; }

    struct PoreMassSourceSummary
    {
        Scalar gasMassSource = 0.0;          // [kg] continuum gas source this PDE step
        Scalar liquidMassSource = 0.0;       // [kg] continuum liquid source/sink this PDE step
        Scalar bubbleInjectedGasMass = 0.0;  // [kg] gas injected as discrete bubbles this PDE step
        Scalar gasMassInIterate = 0.0;       // [kg] continuum source already included in x
    };

    PoreMassSourceSummary poreMassSourceSummary(std::size_t poreDofIdx) const
    {
        PoreMassSourceSummary s;

        auto fvGeometry = localView(this->gridGeometry());
        // This is also queried when reserving dissolution capacity. Visit only
        // incident throats rather than scanning the network for each bubble.
        for (const auto eIdx : rankedThroatsOfPore_[poreDofIdx])
        {
            const auto element = this->gridGeometry().element(eIdx);
            fvGeometry.bind(element);

            for (const auto& scv : scvs(fvGeometry))
            {
                if (scv.dofIndex() != poreDofIdx)
                    continue;

                const auto localDofIdx = scv.localDofIndex();

                // Bubble/dissolution continuum sources are already stored as kg
                s.gasMassSource += bubbleGasSource_[eIdx][localDofIdx];
                if (!iterateGasSource_.empty())
                    s.gasMassInIterate += iterateGasSource_[eIdx][localDofIdx];
                s.liquidMassSource += bubbleLiquidSource_[eIdx][localDofIdx];

                // Bubble injection accumulator, also kg
                s.bubbleInjectedGasMass += bubbleInjectedGasMass_[eIdx][localDofIdx];

                // Ordinary continuum source: kg/m³/s -> kg over current dt
                if (!bubbleSource_ && isBottomBoundaryPore_(scv))
                {
                    const Scalar m = scvSourceTerm_ * scv.volume() * currentDt_;
                    s.gasMassSource += m;
                    if (!iterateGasSource_.empty())
                        s.gasMassInIterate += m;
                    s.liquidMassSource -= m;
                }
            }
        }

        return s;
    }

    struct GasStatistics
    {
        Scalar continuumGasMassAdded = 0.0;
        Scalar bubbleGasMassAdded = 0.0;

        Scalar dissolvedBubbleGasMass = 0.0;

        Scalar bubbleGasExitedTopMass = 0.0;
        Scalar continuumGasExitedTopMass = 0.0;
        Scalar continuumWaterExitedTopMass = 0.0;
    };

    GasStatistics& gasStats() { return gasStats_; }
    const GasStatistics& gasStats() const { return gasStats_; }

    void recordAcceptedOrdinaryContinuumSource()
    {
        if (!bubbleSource_)
            gasStats_.continuumGasMassAdded += totalSourceTerm_ * currentDt_;
    }

    struct BubbleState
    {
        std::vector<std::array<Scalar, 2>> bubbleGasSource;
        std::vector<std::array<Scalar, 2>> bubbleLiquidSource;
        std::vector<std::array<Scalar, 2>> bubbleInjectedGasMass;
        std::vector<std::array<Scalar, 2>> bubbleVolumeInSCV;
        std::vector<std::array<Scalar, 2>> prevBubbleVolumeInSCV;
        std::vector<Scalar> bubbleVolumeMovedInThroat;

        std::vector<bool> bubblesInThroatCached;
        std::vector<Scalar> viscousPressureDropInThroatCached;
        std::vector<Scalar> conductanceRatioInThroatCached;

        GasStatistics gasStats;
        Scalar currentDt = 0.0;
    };

    BubbleState getBubbleState() const
    {
        return BubbleState{
            bubbleGasSource_,
            bubbleLiquidSource_,
            bubbleInjectedGasMass_,
            bubbleVolumeInSCV_,
            prevBubbleVolumeInSCV_,
            bubbleVolumeMovedInThroat_,
            bubblesInThroatCached_,
            viscousPressureDropInThroatCached_,
            conductanceRatioInThroatCached_,
            gasStats_,
            currentDt_
        };
    }

    void restoreBubbleState(const BubbleState& state)
    {
        restoreBubbleReplayState(state);

        if (debugOutput_)
            std::cout << "Restoring bubble state impact on Problem.\n";
        bubblesInThroatCached_ = state.bubblesInThroatCached;
        viscousPressureDropInThroatCached_ = state.viscousPressureDropInThroatCached;
        conductanceRatioInThroatCached_ = state.conductanceRatioInThroatCached;
    }

    void restoreBubbleReplayState(const BubbleState& state)
    {
        if (debugOutput_)
            std::cout << "Restoring bubble replay state, keeping throat cache.\n";

        bubbleGasSource_ = state.bubbleGasSource;
        bubbleLiquidSource_ = state.bubbleLiquidSource;
        bubbleInjectedGasMass_ = state.bubbleInjectedGasMass;
        bubbleVolumeInSCV_ = state.bubbleVolumeInSCV;
        prevBubbleVolumeInSCV_ = state.prevBubbleVolumeInSCV;
        bubbleVolumeMovedInThroat_ = state.bubbleVolumeMovedInThroat;

        gasStats_ = state.gasStats;
        currentDt_ = state.currentDt;
    }

    void resizeParticleAdvectionFluxCache(std::size_t numThroats)
    {
        particleAdvectionWettingFlux_.assign(numThroats, 0.0);
    }

    void beginParticleAdvectionFluxCollection() const
    {
        collectParticleAdvectionFlux_ = true;
        std::fill(
            particleAdvectionWettingFlux_.begin(),
            particleAdvectionWettingFlux_.end(),
            0.0
        );
    }

    void endParticleAdvectionFluxCollection() const
    {
        collectParticleAdvectionFlux_ = false;
    }

    bool collectParticleAdvectionFlux() const
    {
        return collectParticleAdvectionFlux_;
    }

    void setParticleAdvectionWettingFlux(std::size_t throatIdx, Scalar fluxS0ToS1) const
    {
        if (collectParticleAdvectionFlux_)
            particleAdvectionWettingFlux_[throatIdx] = fluxS0ToS1;
    }

    Scalar particleAdvectionWettingFlux(std::size_t throatIdx) const
    {
        return particleAdvectionWettingFlux_[throatIdx];
    }

private:

    // rank the alignment of the pore-throats associated with each pore body.
    // The alignment is determined from the gravity field.
    // TODO: this whole function is probably outdated at this point, since bubbles can move also by advection...
    void buildThroatRanking_(const GridGeometry& gg)
    {
        const auto& gv = gg.gridView();
        const auto numElems = gv.size(0);
        const auto numPores = gg.numDofs();

        // --- storage for throat orientation/connectivity ---
        throatDirUp_.assign(numElems, GlobalPosition(0.0));
        throatX0_.assign(numElems, GlobalPosition(0.0));
        gAligned_.assign(numElems, 0.0);

        localDofIdxS0S1OfThroat_.assign(numElems, {0, 1});
        poreDofIdxS0S1OfThroat_.assign(numElems, {0, 0});

        isOutletThroat_.assign(numElems, false);
        inletPores_.clear();

        // temporary: per pore list of (score, eIdx)
        std::vector<std::vector<std::pair<Scalar, int>>> candidates(numPores);

        auto fvGeometry = localView(gg);

        // ---------- first pass ----------
        // Build:
        // 1) throat orientation data
        // 2) S0/S1 local+pore connectivity
        // 3) ranking candidates for each pore
        for (const auto& element : elements(gv))
        {
            const auto eIdx = static_cast<int>(gg.elementMapper().index(element));
            fvGeometry.bind(element);

            // ----- geometry/orientation of throat -----
            const auto geom = element.geometry();
            const auto c0 = geom.corner(0);
            const auto c1 = geom.corner(1);

            GlobalPosition t = c1 - c0;
            const Scalar L = t.two_norm();

            if (L < 1e-16)
                DUNE_THROW(Dune::InvalidStateException, "Very short throat detected..");

            GlobalPosition tHat = t;
            tHat /= L;

            const auto mid = (c0 + c1) * 0.5;
            GlobalPosition buoy = this->spatialParams().gravity(mid);
            buoy *= -1.0; // buoyancy opposite gravity

            // orient tHat so it points "up"
            if (buoy * tHat < 0.0)
                tHat *= -1.0;

            throatDirUp_[eIdx] = tHat;

            const Scalar p0 = c0 * tHat;
            const Scalar p1 = c1 * tHat;
            throatX0_[eIdx] = (p0 <= p1) ? c0 : c1; // x0 = down end

            gAligned_[eIdx] = buoy * tHat;

            // ----- get the two SCVs and determine S0/S1 -----
            const SubControlVolume* scvPtr[2] = {nullptr, nullptr};
            int k = 0;
            for (const auto& scv : scvs(fvGeometry))
                scvPtr[k++] = &scv;
            assert(k == 2);

            const auto& scvA = *scvPtr[0];
            const auto& scvB = *scvPtr[1];

            bool first = true;
            Scalar tMin = 0.0, tMax = 0.0;
            std::size_t localS0 = 0, localS1 = 0;
            std::size_t poreS0 = 0, poreS1 = 0;

            for (const auto& scv : scvs(fvGeometry))
            {
                const Scalar tau = (scv.center() - throatX0_[eIdx]) * throatDirUp_[eIdx];

                if (first)
                {
                    first = false;
                    tMin = tMax = tau;
                    localS0 = localS1 = scv.localDofIndex();
                    poreS0  = poreS1  = scv.dofIndex();
                }
                else
                {
                    if (tau < tMin)
                    {
                        tMin = tau;
                        localS0 = scv.localDofIndex();
                        poreS0  = scv.dofIndex();
                    }
                    if (tau > tMax)
                    {
                        tMax = tau;
                        localS1 = scv.localDofIndex();
                        poreS1  = scv.dofIndex();
                    }
                }
            }

            localDofIdxS0S1OfThroat_[eIdx] = {localS0, localS1};
            poreDofIdxS0S1OfThroat_[eIdx]  = {poreS0, poreS1};

            // ----- ranking scores seen from each pore -----
            const auto xS0 = (poreS0 == scvA.dofIndex()) ? scvA.center() : scvB.center();
            const auto xS1 = (poreS1 == scvA.dofIndex()) ? scvA.center() : scvB.center();

            GlobalPosition dS0 = xS1; dS0 -= xS0; // S0 -> S1
            GlobalPosition dS1 = xS0; dS1 -= xS1; // S1 -> S0

            const Scalar LS0 = dS0.two_norm();
            const Scalar LS1 = dS1.two_norm();

            if (LS0 > 0.0 && LS1 > 0.0)
            {
                dS0 /= LS0;
                dS1 /= LS1;

                GravityVector bS0 = this->spatialParams().gravity(xS0); bS0 *= -1.0;
                GravityVector bS1 = this->spatialParams().gravity(xS1); bS1 *= -1.0;

                const Scalar scoreS0 = bS0 * dS0; // from pore S0 into throat
                const Scalar scoreS1 = bS1 * dS1; // from pore S1 into throat

                candidates[poreS0].push_back({scoreS0, eIdx});
                candidates[poreS1].push_back({scoreS1, eIdx});
            }
        }

        // ---------- build ranking ----------
        rankedThroatsOfPore_.assign(numPores, {});

        for (std::size_t p = 0; p < numPores; ++p)
        {
            auto& c = candidates[p];

            std::sort(c.begin(), c.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });

            rankedThroatsOfPore_[p].reserve(c.size());

            for (const auto& [score, eIdx] : c)
            {
                rankedThroatsOfPore_[p].push_back(eIdx);
            }
        }

        // ---------- inlet/outlet detection ----------
        int outlets = 0;
        for (const auto& element : elements(gv))
        {
            const auto throatIdx = gg.elementMapper().index(element);

            const auto poreS1 = poreDofIdxS0S1OfThroat_[throatIdx][1];

            if (gg.poreLabel(poreS1) == 6)
            {
                isOutletThroat_[throatIdx] = true;
                ++outlets;
            }
        }

        // Select one injection throat for every inlet pore. The inlet pore may be
        // either endpoint of that throat, so retain its local endpoint and s position.
        for (std::size_t poreIdx = 0; poreIdx < numPores; ++poreIdx)
        {
            if (gg.poreLabel(poreIdx) != 4)
                continue;

            const auto& ranked = rankedThroatsOfPore_[poreIdx];
            if (ranked.empty())
                DUNE_THROW(Dune::InvalidStateException, "Inlet pore has no connected throat");

            const auto throatIdx = static_cast<std::size_t>(ranked.front());
            if (poreDofIdxS0S1OfThroat_[throatIdx][0] == poreIdx)
            {
                inletPores_.push_back({poreIdx, throatIdx, localDofIdxS0S1OfThroat_[throatIdx][0], 0.0});
            }
            else if (poreDofIdxS0S1OfThroat_[throatIdx][1] == poreIdx)
            {
                inletPores_.push_back({poreIdx, throatIdx, localDofIdxS0S1OfThroat_[throatIdx][1], 1.0});
            }
            else
                DUNE_THROW(Dune::InvalidStateException, "Ranked inlet throat is not connected to inlet pore");
        }

        std::cout << "[Problem] Inlet pores: " << inletPores_.size() << ", outlets: " << outlets << "\n";
    }

    bool isTopBoundaryPore_(std::size_t dofIdxGlobal) const
    {
        return this->gridGeometry().poreLabel(dofIdxGlobal) == 6;
    }

    bool isBottomBoundaryPore_(std::size_t dofIdxGlobal) const
    {
        return this->gridGeometry().poreLabel(dofIdxGlobal) == 4;
    }

    bool isBottomBoundaryPore_(const SubControlVolume& scv) const
    {
        return this->gridGeometry().poreLabel(scv.dofIndex()) == 4;
    }

    bool isTopBoundaryPore_(const SubControlVolume& scv) const
    {
        return this->gridGeometry().poreLabel(scv.dofIndex()) == 6;
    }

    int vtpOutputFrequency_;
    Scalar pressureGradient_, hydrostaticPressure_;
    Scalar oxygenFlux_;
    Scalar clSurfaceArea_;
    Scalar bottomScvCount_, bottomScvVolume_;
    Scalar scvSourceTerm_ = 0.0;
    Scalar totalSourceTerm_ = 0.0;
    GasStatistics gasStats_;
    std::vector<std::array<Scalar, 2>> iterateGasSource_;
    mutable std::vector<std::array<Scalar, 2>> bubbleGasSource_, bubbleLiquidSource_, bubbleInjectedGasMass_; // [kg] per scv (eIdx & localDofIdx)
    mutable std::vector<std::array<Scalar, 2>> bubbleVolumeInSCV_; // [m^3] per scv (eIdx & localDofIdx)
    mutable std::vector<std::array<Scalar, 2>> prevBubbleVolumeInSCV_; // [m^3] scv (eIdx & localDofIdx)
    mutable std::vector<Scalar> bubbleVolumeMovedInThroat_; // [m^3] net moved bubble volume during current PDE step
    mutable bool collectParticleAdvectionFlux_ = false;
    mutable std::vector<Scalar> particleAdvectionWettingFlux_;
    Scalar currentDt_ = 0.0; // [s]
    std::vector<std::vector<int>>   rankedThroatsOfPore_;  // eIdx list, best->worst
    bool bubbleSource_;
    bool debugOutput_ = false;
    std::vector<bool> bubblesInThroatCached_;
    std::vector<Scalar> viscousPressureDropInThroatCached_;
    std::vector<Scalar> conductanceRatioInThroatCached_;
    std::vector<GlobalPosition> throatDirUp_;
    std::vector<GlobalPosition> throatX0_;
    std::vector<Scalar> gAligned_;
    std::vector<std::array<std::size_t, 2>> localDofIdxS0S1OfThroat_;
    std::vector<std::array<std::size_t, 2>> poreDofIdxS0S1OfThroat_;
    std::vector<InletPore> inletPores_;
    std::vector<bool> isOutletThroat_;
};
} //end namespace Dumux

#endif
