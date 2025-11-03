// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux-Course contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 *
 * \brief A simple Darcy test problem (cell-centered finite volume method).
 */
#ifndef DUMUX_COURSE_EX_COUPLING_MODELS_PM_SUBPROBLEM_HH_KRS
#define DUMUX_COURSE_EX_COUPLING_MODELS_PM_SUBPROBLEM_HH_KRS

#include <dumux/common/properties.hh>
#include <dumux/common/boundarytypes.hh>
#include <dumux/common/timeloop.hh>
#include <dumux/common/numeqvector.hh>
#include <dumux/io/gnuplotinterface.hh>
#include <dumux/common/metadata.hh>

#include <dumux/porousmediumflow/problem.hh>

namespace Dumux {

/*!
 * \brief The porous medium flow sub problem
 */
template <class TypeTag>
class PorousMediumSubProblem : public PorousMediumFlowProblem<TypeTag>
{
    using ParentType = PorousMediumFlowProblem<TypeTag>;
    using GridView = typename GetPropType<TypeTag, Properties::GridGeometry>::GridView;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using PrimaryVariables = GetPropType<TypeTag, Properties::PrimaryVariables>;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;
    using NumEqVector = Dumux::NumEqVector<PrimaryVariables>;
    using BoundaryTypes = Dumux::BoundaryTypes<GetPropType<TypeTag, Properties::ModelTraits>::numEq()>;
    using FVElementGeometry = typename GetPropType<TypeTag, Properties::GridGeometry>::LocalView;
    using SubControlVolume = typename FVElementGeometry::SubControlVolume;
    using SubControlVolumeFace = typename FVElementGeometry::SubControlVolumeFace;
    using FVGridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    using GridVariables = GetPropType<TypeTag, Properties::GridVariables>;
    using ElementFluxVariablesCache = typename GridVariables::GridFluxVariablesCache::LocalView;

    // copy some indices for convenience
    using Indices = typename GetPropType<TypeTag, Properties::ModelTraits>::Indices;
    // grid and world dimension
    static constexpr int dim = GridView::dimension;
    static constexpr int dimworld = GridView::dimensionworld;

    // primary variable indices
    static constexpr int conti0EqIdx = Indices::conti0EqIdx;
    static constexpr int pressureIdx = Indices::pressureIdx;
    static constexpr int phaseIdx = 0;

    // set the `transportCompIdx` to `Indices::switchIdx`.
    static constexpr int transportCompIdx = Indices::switchIdx;

    using Element = typename GridView::template Codim<0>::Entity;
    using GlobalPosition = Dune::FieldVector<Scalar, dimworld>;

    using CouplingManager = GetPropType<TypeTag, Properties::CouplingManager>;
    using TimeLoopPtr = std::shared_ptr<TimeLoop<Scalar>>;

public:
    PorousMediumSubProblem(std::shared_ptr<const FVGridGeometry> fvGridGeometry,
                           std::shared_ptr<CouplingManager> couplingManager)
    : ParentType(fvGridGeometry, "PorousMedium"),
    eps_(1e-7),
    couplingManager_(couplingManager)
    {
        moleFraction_ = getParamFromGroup<Scalar>(this->paramGroup(), "Problem.MoleFraction");
        saturation_ = getParamFromGroup<Scalar>(this->paramGroup(), "Problem.Saturation");
        bottommolarflux_ = getParamFromGroup<Scalar>(this->paramGroup(), "Problem.BottomMolarFlux", 0.0);

        // initialize flux output file (.json)
        exportFluxes_ = getParamFromGroup<bool>(this->paramGroup(), "Problem.ExportFluxes", false);
        if (exportFluxes_)
        {
            fluxFileName_ = "flux_" + getParam<std::string>("Problem.Name");
            simulationKey_ = getParam<std::string>("Problem.Name", "case1");
            initializeFluxOutput();
        }
    }

    void initializeFluxOutput()
    {
        Dumux::MetaData::Collector collector;
        if (Dumux::MetaData::jsonFileExists(fluxFileName_))
            Dumux::MetaData::readJsonFile(collector, fluxFileName_);
        Dumux::MetaData::writeJsonFile(collector, fluxFileName_);
    }

    void startFluxEvaluation()
    {
        // Get Interface Data
        std::vector<GlobalPosition> faceLocation;
        std::vector<Scalar> faceArea;

        for (const auto& element : elements(this->gridGeometry().gridView()))
        {
            auto fvGeometry = localView(this->gridGeometry());
            fvGeometry.bindElement(element);

            for (auto&& scvf : scvfs(fvGeometry))
            {
                if (!couplingManager().isCoupledEntity(CouplingManager::darcyIdx, scvf))
                    continue;
                faceLocation.push_back(scvf.ipGlobal());
                faceArea.push_back(scvf.area());
            }
        }
        std::vector<Scalar> faceEvaporation(faceArea.size(), 0.0);

        Dumux::MetaData::Collector collector;
        if (Dumux::MetaData::jsonFileExists(fluxFileName_))
            Dumux::MetaData::readJsonFile(collector, fluxFileName_);
        collector[simulationKey_]["Time"]= {0.0};
        collector[simulationKey_]["TimeStepIdx"]= {0};
        collector[simulationKey_]["FaceCenterCoordinates"] = faceLocation;
        collector[simulationKey_]["FaceLength"] = faceArea;
        collector[simulationKey_]["FaceEvaporation"] = {faceEvaporation};
        collector[simulationKey_]["FluxOverFullSurface"] = {0.0};
        Dumux::MetaData::writeJsonFile(collector, fluxFileName_);
    }

    template<class SolutionVector, class GridVariables>
    void postTimeStep(const SolutionVector& curSol,
                      const GridVariables& gridVariables)

    {
        evaluateInterfaceFluxes(curSol, gridVariables);
    }

    template<class SolutionVector, class GridVariables>
    void evaluateInterfaceFluxes(const SolutionVector& curSol,
                                 const GridVariables& gridVariables)

    {
        std::vector<Scalar> faceEvaporation;

        for (const auto& element : elements(this->gridGeometry().gridView()))
        {
            auto fvGeometry = localView(this->gridGeometry());
            fvGeometry.bindElement(element);

            auto elemVolVars = localView(gridVariables.curGridVolVars());
            elemVolVars.bindElement(element, fvGeometry, curSol);

            for (auto&& scvf : scvfs(fvGeometry))
            {
                if (!couplingManager().isCoupledEntity(CouplingManager::darcyIdx, scvf))
                    continue;

                // Use "massCouplingCondition" from the couplingManager here
                NumEqVector values = couplingManager().couplingData().massCouplingCondition(element, fvGeometry, elemVolVars, scvf);

                const Scalar A = scvf.area(); // [m] in 2D (face length), [m^2] in 3D
                Scalar extr = 1.0;
                if constexpr (requires { this->gridGeometry().extrusionFactor(scvf); })
                    extr = this->gridGeometry().extrusionFactor(scvf); // [m] in 2D, 1 in 3D
                // unit conversion to [mm/d] (water-equivalent layer)
                const Scalar Jmol = values[transportCompIdx]; // [mol/(m^2 s)]
                const Scalar Mw = FluidSystem::molarMass(FluidSystem::H2OIdx); // [kg/mol]
                const Scalar rhoW = 1000.0;                  // [kg/m^3]
                const Scalar secPerDay = 86400.0;

                // In 2D: A[m] * extr[m] -> area [m^2]; in 3D: extr=1 and A is already [m^2]
                const Scalar faceFluxMmPerDay = (Jmol * Mw / rhoW) * A * extr * secPerDay * 1000.0; // -> [mm/d] per face

                faceEvaporation.push_back(faceFluxMmPerDay);
            }
        }
        Scalar fluxOverFullSurface = std::accumulate(faceEvaporation.begin(), faceEvaporation.end(), 0.0);

        if (exportFluxes_){
            Dumux::MetaData::Collector collector;
            if (Dumux::MetaData::jsonFileExists(fluxFileName_))
                Dumux::MetaData::readJsonFile(collector, fluxFileName_);
            collector[simulationKey_]["Time"].push_back(time());
            collector[simulationKey_]["TimeStepIdx"].push_back(timeStepIndex());
            collector[simulationKey_]["FaceEvaporation"].push_back(faceEvaporation);
            collector[simulationKey_]["FluxOverFullSurface"].push_back(fluxOverFullSurface);
            Dumux::MetaData::writeJsonFile(collector, fluxFileName_);
            std::cout << "Total flux per local method = " << fluxOverFullSurface << "\n";
        }
    }

    /*!
     * \brief Specifies which kind of boundary condition should be
     *        used for which equation on a given boundary control volume.
     *
     * \param element The element
     * \param scvf The boundary sub control volume face
     */
    BoundaryTypes boundaryTypes(const Element& element, const SubControlVolumeFace& scvf) const
    {
        BoundaryTypes values;
        values.setAllNeumann();

        const auto& pos = scvf.center();

        if (onLowerBoundary_(pos)){
            values.setDirichlet(Indices::pressureIdx);
            values.setNeumann(Indices::conti0EqIdx + FluidSystem::H2OIdx);
            values.setNeumann(Indices::conti0EqIdx + FluidSystem::AirIdx);
        }

        if (couplingManager().isCoupledEntity(CouplingManager::darcyIdx, scvf))
            values.setAllCouplingNeumann();

        return values;
    }

    /*!
     * \brief Evaluate the boundary conditions for a Neumann control volume.
     *
     * \param element The element for which the Neumann boundary condition is set
     * \param fvGeomentry The fvGeometry
     * \param elemVolVars The element volume variables
     * \param scvf The boundary sub control volume face
     *
     * For this method, the \a values variable stores primary variables.
     */
    template<class ElementVolumeVariables>
    NumEqVector neumann(const Element& element,
                        const FVElementGeometry& fvGeometry,
                        const ElementVolumeVariables& elemVolVars,
                        const ElementFluxVariablesCache& elemFluxVarsCache,
                        const SubControlVolumeFace& scvf) const
    {
        NumEqVector values(0.0);

        if (couplingManager().isCoupledEntity(CouplingManager::darcyIdx, scvf)){
            values = couplingManager().couplingData().massCouplingCondition(element, fvGeometry, elemVolVars, scvf);
        } else if (onLowerBoundary_(scvf.center())){ 
            // bottom injection: component molar fluxes [mol/(m^2 s)], positive INTO domain
            const Scalar Jtot = bottommolarflux_;     // set via input params (mol m^-2 s^-1)
            const Scalar yAir = 1.0;                  // dry air
            const Scalar yH2O = 0.0;                  // no water in inflow gas

            values[Indices::conti0EqIdx + FluidSystem::AirIdx] =  Jtot * yAir;
            values[Indices::conti0EqIdx + FluidSystem::H2OIdx] =  Jtot * yH2O;
        }

        return values;
    }

    /*!
     * \brief Evaluate the source term for all phases within a given
     *        sub-control-volume.
     *
     * \param element The element for which the source term is set
     * \param fvGeomentry The fvGeometry
     * \param elemVolVars The element volume variables
     * \param scv The subcontrolvolume
     */
    template<class ElementVolumeVariables>
    NumEqVector source(const Element& element,
                       const FVElementGeometry& fvGeometry,
                       const ElementVolumeVariables& elemVolVars,
                       const SubControlVolume& scv) const
    { return NumEqVector(0.0); }

    /*!
     * \brief Evaluate the initial value for a control volume.
     *
     * \param element The element
     *
     * For this method, the \a priVars parameter stores primary
     * variables.
     */
    PrimaryVariables initialAtPos(const GlobalPosition& globalPos) const
    {
        static const Scalar porousmediumPressure = getParamFromGroup<Scalar>("PorousMedium", "Problem.Pressure");

        PrimaryVariables values(0.0);
        values[pressureIdx] = porousmediumPressure;

        // Declare here which phases are present.
        values.setState(Indices::bothPhases);

        // TODO: dumux-course-task 2.C:
        // Change initial condition to 2p system with liquid saturation of 0.1
        values[transportCompIdx] = saturation_;

        return values;
    }

    //! Set the coupling manager
    void setCouplingManager(std::shared_ptr<CouplingManager> cm)
    { couplingManager_ = cm; }

    //! Get the coupling manager
    const CouplingManager& couplingManager() const
    { return *couplingManager_; }

    void setTimeLoop(TimeLoopPtr timeLoop)
    { timeLoop_ = timeLoop; }

    Scalar time() const
    { return timeLoop_->time(); }

    int timeStepIndex() const
    { return timeLoop_->timeStepIndex(); }

private:
    bool onLeftBoundary_(const GlobalPosition &globalPos) const
    { return globalPos[0] < this->gridGeometry().bBoxMin()[0] + eps_; }

    bool onRightBoundary_(const GlobalPosition &globalPos) const
    { return globalPos[0] > this->gridGeometry().bBoxMax()[0] - eps_; }

    bool onLowerBoundary_(const GlobalPosition &globalPos) const
    { return globalPos[1] < this->gridGeometry().bBoxMin()[1] + eps_; }

    bool onUpperBoundary_(const GlobalPosition &globalPos) const
    { return globalPos[1] > this->gridGeometry().bBoxMax()[1] - eps_; }

    Scalar eps_;
    Scalar moleFraction_;
    Scalar saturation_;
    Scalar bottommolarflux_;
    TimeLoopPtr timeLoop_;
    std::shared_ptr<CouplingManager> couplingManager_;

    // Flux output
    std::string fluxFileName_;
    std::string simulationKey_;
    bool exportFluxes_;
};

} //end namespace Dumux

#endif
