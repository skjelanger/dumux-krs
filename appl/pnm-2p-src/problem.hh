// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 *
 * \brief A test problem for the two-phase pore network model.
 */
#ifndef DUMUX_PNM2P_PROBLEM_HH_KRS_SRC
#define DUMUX_PNM2P_PROBLEM_HH_KRS_SRC

#include <dumux/common/boundarytypes.hh>
#include <dumux/common/parameters.hh>
#include <dumux/porenetwork/2p/model.hh>
#include <dumux/porousmediumflow/problem.hh>

namespace Dumux {

template <class TypeTag>
class DrainageProblem;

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
    using Vector = Dune::FieldVector<Scalar, GridView::dimensionworld>;

    // copy some indices for convenience
    using Indices = typename GetPropType<TypeTag, Properties::ModelTraits>::Indices;
    using Labels = GetPropType<TypeTag, Properties::Labels>;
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
        pc_ = getParam<Scalar>("Problem.CapillaryPressure");
        outletPressure_ = getParam<Scalar>("Problem.OutletPressure", 1e5);
        pressureGradient_ = getParam<Scalar>("Problem.PressureGradient", 1e4);
        oxygenFlux_ = getParam<Scalar>("Problem.OxygenFlux", 1e-3); // [kg/m²s]
        clSurfaceArea_ = getParam<Scalar>("Problem.ClSurfaceArea", 1e-7); // [m²]

        // Count how many SCVs belong to bottom boundary pores
        bottomScvCount_ = 0;
        const auto& gv = gridGeometry->gridView();
        // Loop over all elements
        for (const auto& element : elements(gv))
        {
            auto fvGeometry = localView(*gridGeometry).bind(element);

            // Loop over SCVs of this element
            for (const auto& scv : scvs(fvGeometry))
            {
                if (isBottomBoundaryPore_(scv))
                    bottomScvCount_++;
            }
        }

        scvSourceTerm_ = oxygenFlux_ *clSurfaceArea_ / bottomScvCount_ ; // [kg/s]

        // Print the result
        if (Dune::MPIHelper::instance().rank() == 0)
        {
            std::cout << "Number of bottom-boundary SCVs = " 
                    << bottomScvCount_ << std::endl;
        }

        // --- PRINT GRAVITY ONCE (rank 0) ---
        GlobalPosition x(0.0);
        const GravityVector& g = this->spatialParams().gravity(x); 
        if (Dune::MPIHelper::instance().rank() == 0){
            std::cout << "Gravity enabled? "
                      << std::boolalpha << getParam<bool>("Problem.EnableGravity", false)
                      << " , g = " << g << " [m/s^2]\n";
            std::cout <<  "pwIdx: " << pwIdx << ". snIdx: " << snIdx << ". wPhaseIdx: " << wPhaseIdx << ". nPhaseIdx: " << nPhaseIdx << " \n";
            std::cout <<  "oxygenFlux_: " << oxygenFlux_ << ". clSurfaceArea_: " << clSurfaceArea_ << " \n";
        }
    }

    /*!
     * \name Simulation steering
     */
    // \{

    /*!
     * \name Problem parameters
     */
    // \{

    bool shouldWriteOutput(const int timeStepIndex, const GridVariables& gridVariables) const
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
        if (isTopBoundaryPore_(scv)){
            bcTypes.setAllDirichlet();
        } else {
            bcTypes.setAllNeumann();
        }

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

        if (isTopBoundaryPore_(scv)){
            values[pwIdx] = outletPressure_ + (pressureGradient_ * scv.center()[0]);
            values[snIdx] = 0.0;
        }
        return values;
    }

    // \}

    /*!
     * \name Volume terms
     */
    // \{

    //! Evaluate the source term for all phases within a given sub-control-volume.
    PrimaryVariables source(const Element& element,
                            const FVElementGeometry& fvGeometry,
                            const ElementVolumeVariables& elemVolVars,
                            const SubControlVolume& scv) const
    {
        PrimaryVariables values(0.0);

        if (isBottomBoundaryPore_(scv)) {
            Scalar poreSource = scvSourceTerm_ / scv.volume(); // [kg/m³s]
            //std::cout <<"scvSourceTerm_ : " << scvSourceTerm_  << ". scv.volume(): " << scv.volume() << ". pore souce: " << poreSource << "\n";
            values[nPhaseIdx] = poreSource;  
            values[wPhaseIdx] = -1.0 * poreSource;  
        }
        return values;
    }
    // \}

    //! Evaluate the initial value for a control volume.
    PrimaryVariables initial(const Vertex& vertex) const
    {
        PrimaryVariables values(0.0);
        values[pwIdx] = outletPressure_ + (pressureGradient_ * vertex.geometry().center()[0]);

        // get global index of pore
        const auto dofIdxGlobal = this->gridGeometry().vertexMapper().index(vertex);
        if (isTopBoundaryPore_(dofIdxGlobal)){
            values[snIdx] = 0.0;
        } else {
            values[snIdx] = 0.0;
        }
        
#if !ISOTHERMAL
        values[temperatureIdx] = 273.15 + 10;
#endif
        return values;
    }

    //!  Evaluate the initial invasion state of a pore throat
    bool initialInvasionState(const Element& element) const
    { return false; }

    // \}

private:

    bool isTopBoundaryPore_(std::size_t dofIdxGlobal) const
    {
        return this->gridGeometry().poreLabel(dofIdxGlobal) == 6;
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
    Scalar pc_;
    Scalar pressureGradient_;
    Scalar outletPressure_;
    Scalar oxygenFlux_;
    Scalar clSurfaceArea_;
    Scalar bottomScvCount_;
    Scalar scvSourceTerm_;
};
} //end namespace Dumux

#endif
