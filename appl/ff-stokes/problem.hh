// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightInfo: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 * \ingroup NavierStokesTests
 * \brief Pore flow test for the diamond grid (Navier-)Stokes model.
 */

#ifndef DUMUX_TEST_STOKES_PERMEABILITY_UPSCALING_PROBLEM_HH_KRS
#define DUMUX_TEST_STOKES_PERMEABILITY_UPSCALING_PROBLEM_HH_KRS

#include <dune/common/float_cmp.hh>

#include <dumux/common/properties.hh>
#include <dumux/common/parameters.hh>

#include <dumux/freeflow/navierstokes/momentum/fluxhelper.hh>
#include <dumux/freeflow/navierstokes/scalarfluxhelper.hh>
#include <dumux/freeflow/navierstokes/mass/1p/advectiveflux.hh>
#include <dumux/discretization/method.hh>

namespace Dumux {

/*!
 * \ingroup NavierStokesTests
 * \brief  Test problem of the pore flow test for permeability upscaling
 */
template <class TypeTag, class BaseProblem>
class PoreFlowTestProblem : public BaseProblem
{
    using ParentType = BaseProblem;

    using BoundaryTypes = typename ParentType::BoundaryTypes;
    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    using FVElementGeometry = typename GridGeometry::LocalView;
    using SubControlVolume = typename FVElementGeometry::SubControlVolume;
    using SubControlVolumeFace = typename FVElementGeometry::SubControlVolumeFace;
    using Indices = typename GetPropType<TypeTag, Properties::ModelTraits>::Indices;
    using ModelTraits = GetPropType<TypeTag, Properties::ModelTraits>;
    using InitialValues = typename ParentType::InitialValues;
    using Sources = typename ParentType::Sources;
    using DirichletValues = typename ParentType::DirichletValues;
    using BoundaryFluxes = typename ParentType::BoundaryFluxes;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using SolutionVector = GetPropType<TypeTag, Properties::SolutionVector>;

    static constexpr auto dimWorld = GridGeometry::GridView::dimensionworld;
    using Element = typename FVElementGeometry::Element;
    using GlobalPosition = typename Element::Geometry::GlobalCoordinate;

    using CouplingManager = GetPropType<TypeTag, Properties::CouplingManager>;

public:
    PoreFlowTestProblem(std::shared_ptr<const GridGeometry> gridGeometry,
                        std::shared_ptr<CouplingManager> couplingManager)
    : ParentType(gridGeometry, couplingManager)
    {
        g_ = getParam<Scalar>("Problem.GForce", 1);
        liquidDensity_ = getParam<Scalar>("Component.LiquidDensity", 1000.0);
        liquidViscosity_ = getParam<Scalar>("Component.LiquidDynamicViscosity", 4.656e-4);
        length_ = (this->gridGeometry().bBoxMax()[2]-this->gridGeometry().bBoxMin()[2]);
        deltaP_ = -g_ * 9.81 * liquidDensity_ * length_;
        surfaceTension_ = getParam<Scalar>("Component.SurfaceTension", 0.0662);
        bubbleRadius_ = getParam<Scalar>("Component.BubbleRadius", 1e-5);
        bubblePressure_ = 2*surfaceTension_ / bubbleRadius_;
        bubbleVelocity_ = std::abs((1.0/3.0)*bubbleRadius_*bubbleRadius_ * g_ * 9.81 * (983.19-1.156)/(4.656e-4));
        velocityWalls_ = getParam<bool>("Problem.VelocityWalls", false);
        std::cout << "Delta P: " << deltaP_ << ". length: " << length_ << ". g "<< g_ << ".\n";
        std::cout << "Bubble velocity at walls: " << bubbleVelocity_ << ".\n";
    }

    /*!
     * \brief Specifies which kind of boundary condition should be
     *        used for which equation on a given boundary control volume.
     *
     * \param globalPos The position of the center of the finite volume
     */
    BoundaryTypes boundaryTypesAtPos(const GlobalPosition &globalPos) const
    {
        BoundaryTypes values;

        if constexpr (ParentType::isMomentumProblem())
        {
            if (isOutlet_(globalPos) || isInlet_(globalPos)){
                values.setAllNeumann();
            }
            else if (isBubble_(globalPos)){
                values.setAllDirichlet();
            }
            else {
                values.setAllDirichlet();
            }
        }
        else 
        {
            values.setNeumann(Indices::conti0EqIdx);
        }

        return values;
    }

    /*!
     * \brief Evaluates the boundary conditions for a Dirichlet control volume.
     * \param globalPos The center of the finite volume which ought to be set.
     */
    DirichletValues dirichletAtPos(const GlobalPosition &globalPos) const
    {
        // no-flow / no-slip
        DirichletValues values(0.0); 
        if (!isBubble_(globalPos) && velocityWalls_){
            values[2] = bubbleVelocity_;
        }       
        return values;
    }

    /*!
     * \brief Evaluates the boundary conditions for a Neumann control volume
     */
    template<class ElementVolumeVariables, class ElementFluxVariablesCache>
    BoundaryFluxes neumann(const Element& element,
                           const FVElementGeometry& fvGeometry,
                           const ElementVolumeVariables& elemVolVars,
                           const ElementFluxVariablesCache& elemFluxVarsCache,
                           const SubControlVolumeFace& scvf) const
    {
        BoundaryFluxes values(0.0);
        const auto& globalPos = scvf.ipGlobal();

        if constexpr (ParentType::isMomentumProblem())
        {
            Scalar p = 0.0;
            if (isInlet_(globalPos)){
                p = deltaP_ ;
            } 
            else if (isBubble_(globalPos)) {
                p = 0.0; 
            }
            values.axpy(p, scvf.unitOuterNormal());
        }
        else
        {
            values = NavierStokesScalarBoundaryFluxHelper<AdvectiveFlux<ModelTraits>>::scalarOutflowFlux(
                *this, element, fvGeometry, scvf, elemVolVars
            );
        }

        return values;
    }

    Scalar densityAtPos(const GlobalPosition& /*x*/) const
    { return liquidDensity_; }

    Scalar effectiveViscosityAtPos(const GlobalPosition& /*x*/) const
    { return liquidViscosity_; }

    Scalar liquidViscosity() const
    { return liquidViscosity_; }

    Scalar length() const
    { return length_; }

    Scalar deltaP() const
    { return deltaP_; }

private:

    bool isInlet_(const GlobalPosition& globalPos) const
    { return globalPos[dimWorld-1] < this->gridGeometry().bBoxMin()[dimWorld-1] + eps_; }

    bool isOutlet_(const GlobalPosition& globalPos) const
    { return globalPos[dimWorld-1] > this->gridGeometry().bBoxMax()[dimWorld-1] - eps_; }

    bool isBubble_(const GlobalPosition& globalPos) const
    {
        // center of the domain
        GlobalPosition c = 0.5*(this->gridGeometry().bBoxMin() + this->gridGeometry().bBoxMax());

        const auto dx = globalPos[0] - c[0];
        const auto dy = globalPos[1] - c[1];
        const auto dz = globalPos[2] - c[2];
        const auto r  = std::sqrt(dx*dx + dy*dy + dz*dz);

        // tolerance: almost a full cell size
        const Scalar h = (this->gridGeometry().bBoxMax()[0] - this->gridGeometry().bBoxMin()[0])
                        / getParam<std::array<double, GridGeometry::GridView::dimension>>("Grid.Cells")[0];
        const Scalar tol = 0.75*h;

        return std::abs(r - bubbleRadius_) < tol;
    }

    static constexpr Scalar eps_ = 1e-8;
    Scalar deltaP_;
    Scalar liquidDensity_;
    Scalar liquidViscosity_;
    Scalar g_;
    Scalar length_;
    Scalar surfaceTension_;
    Scalar bubbleRadius_;
    Scalar bubblePressure_;
    Scalar bubbleVelocity_;
    bool velocityWalls_;
};

} // end namespace Dumux

#endif
