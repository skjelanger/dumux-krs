// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
#ifndef DUMUX_TEST_FREEFLOW_NAVIERSTOKES_3D_CHANNEL_PROBLEM_HH_KRS
#define DUMUX_TEST_FREEFLOW_NAVIERSTOKES_3D_CHANNEL_PROBLEM_HH_KRS

#include <cmath>
#include <numeric>

#include <dune/common/float_cmp.hh>
#include <dune/common/fmatrix.hh>
#include <dune/geometry/quadraturerules.hh>

#include <dumux/common/math.hh>
#include <dumux/common/properties.hh>
#include <dumux/common/parameters.hh>
#include <dumux/io/vtk/function.hh>
#include <dumux/io/grid/griddata.hh>
#include <dumux/discretization/evalsolution.hh>
#include <dumux/discretization/evalgradients.hh>
#include <dumux/discretization/elementsolution.hh>

namespace Dumux {

/*!
 * \brief Test problem for the (Navier-) Stokes model in a 3D channel
 *
 * Benchmark case from
 *   Turek, Schaefer et a (1996) Benchmark computations of laminar flow around cylinder.
 *   Flow Simulation with High-Performance Computers II,
 *   Notes on Numerical Fluid Mechanics 52, 547-566, Vieweg 1996
 *   https://doi.org/10.1007/978-3-322-89849-4_39
 */
template <class TypeTag, class BaseProblem>
class DFGChannelTestProblem : public BaseProblem
{
    using ParentType = BaseProblem;

    using BoundaryTypes = typename ParentType::BoundaryTypes;
    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    using FVElementGeometry = typename GridGeometry::LocalView;
    using SubControlVolume = typename FVElementGeometry::SubControlVolume;
    using SubControlVolumeFace = typename FVElementGeometry::SubControlVolumeFace;
    using Indices = typename GetPropType<TypeTag, Properties::ModelTraits>::Indices;
    using BoundaryFluxes = typename ParentType::BoundaryFluxes;
    using DirichletValues = typename ParentType::DirichletValues;
    using ModelTraits = GetPropType<TypeTag, Properties::ModelTraits>;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using SolutionVector = GetPropType<TypeTag, Properties::SolutionVector>;

    static constexpr int dim = GridGeometry::GridView::dimension;
    static constexpr auto dimWorld = GridGeometry::GridView::dimensionworld;

    using Element = typename GridGeometry::GridView::template Codim<0>::Entity;
    using GlobalPosition = typename Element::Geometry::GlobalCoordinate;
    using VelocityVector = Dune::FieldVector<Scalar, dimWorld>;

    using CouplingManager = GetPropType<TypeTag, Properties::CouplingManager>;
    using Tensor = Dune::FieldMatrix<Scalar, dim, dimWorld>;

public:
    DFGChannelTestProblem(std::shared_ptr<const GridGeometry> gridGeometry, std::shared_ptr<CouplingManager> couplingManager)
    : ParentType(gridGeometry, couplingManager, ParentType::isMomentumProblem() ? "Momentum" : "Mass")
    {
        liquidDensity_ = getParam<Scalar>("Component.LiquidDensity", 983.15);
        bubbleDensity_ = getParam<Scalar>("Component.BubbleDensity", 1.156);
        viscosity_ = getParam<Scalar>("Component.LiquidDynamicViscosity", 4.656e-4);
        gForce_ = getParam<Scalar>("Problem.gForce");
        bubbleRadius_ = getParam<Scalar>("Problem.BubbleRadius");
        surfaceTension_ = getParam<Scalar>("Component.SurfaceTension", 0.0662);

        for (int i = 0; i < dimWorld; ++i)
            domainSize_[i] = gridGeometry->bBoxMax()[i] -  gridGeometry->bBoxMin()[i];

        deltaP_  = domainSize_[2] * liquidDensity_ * 9.81 * gForce_;
        cx = domainSize_[0]*0.5;
        cy = domainSize_[1]*0.5;
        cz = domainSize_[2]*0.5;

        bubblePressure_ = 2*surfaceTension_ / bubbleRadius_;
        bubbleVelocity_ = std::abs((1.0/3.0)*bubbleRadius_*bubbleRadius_ * gForce_ * 9.81 * (liquidDensity_-bubbleDensity_)/(viscosity_));
        velocityWalls_ = getParam<bool>("Problem.VelocityWalls", false);
        std::cout << "Delta P: " << deltaP_  << ". gForce "<< gForce_ << ". bubblePressure: " << bubblePressure_ << ".\n";
        std::cout << "Bubble velocity at walls: " << bubbleVelocity_ << ".\n";
    }

    /*!
     * \brief Specifies which kind of boundary condition should be
     *        used for which equation on a given boundary control volume.
     *
     * \param globalPos The position of the center of the finite volume
     */
    BoundaryTypes boundaryTypesAtPos(const GlobalPosition& globalPos) const
    {
        BoundaryTypes values;

        if constexpr (ParentType::isMomentumProblem()) {
            if (isInlet_(globalPos) || isOutlet_(globalPos) || isBubble_(globalPos))
                values.setAllNeumann(); // Neumann for momentum problem on inlet/outlet/bubble
            else 
                values.setAllDirichlet(); // Dirichlet for momentum on walls
        }
        else {
            values.setNeumann(Indices::conti0EqIdx); // Neumann condition for mass eq on all boundaries.
        }
        return values;
    }

    /*!
     * \brief Evaluates the boundary conditions for a Dirichlet boundary face
     */
    DirichletValues dirichletAtPos(const GlobalPosition& globalPos) const
    {
        DirichletValues values(0.0);

        if constexpr (ParentType::isMomentumProblem()) {
            if (velocityWalls_ && !isInlet_(globalPos) && !isOutlet_(globalPos) && !isBubble_(globalPos))
                values[2] = bubbleVelocity_; // fixed z-velocity on walls.            
        }
        return values;
    }

    /*!
     * \brief Evaluates the boundary conditions for a Neumann boundary face
     *
     * \param element The element for which the Neumann boundary condition is set
     * \param fvGeometry The fvGeometry
     * \param elemVolVars The element volume variables
     * \param elemFaceVars The element face variables
     * \param scvf The boundary sub control volume face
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

        if constexpr (ParentType::isMomentumProblem()){
            // fix the pressure for the momentum problem
            if (isInlet_(globalPos))
                values = deltaP_;
            else if (isOutlet_(globalPos))
                values = 0.0;
            else if (isBubble_(globalPos))
                // SET ONLY THE NORMAL COMPONENT OF THE STRESS SUCH THAT THE TANGENTIAL IS ZERO
            {
                auto n = scvf.unitOuterNormal();
                const auto& fluxVarCache = elemFluxVarsCache[scvf];

                // interpolate velocity gradient at scvf
                Tensor gradV(0.0);
                for (const auto& scv : scvs(fvGeometry))
                {
                    const auto& volVars = elemVolVars[scv];
                    for (int dir = 0; dir < dim; ++dir)
                        gradV[dir].axpy(volVars.velocity(dir), fluxVarCache.gradN(scv.indexInElement()));
                }

                Scalar mu = this->effectiveViscosity(element, fvGeometry, scvf);                
                Scalar p  = this->pressure(element, fvGeometry, scvf);

                // symmetric stress and traction
                auto pV = -p * n;
                auto symGradV = mv(gradV + getTransposed(gradV), n);
                auto sigma_n = pV + mu * symGradV;

                // project onto the normal: (n * sigma_n) * n
                const Scalar normalStress = n * sigma_n;    // scalar
                auto sigma_n_normal = normalStress * n;     // vector

                values[Indices::momentumXBalanceIdx] = sigma_n_normal[0];
                values[Indices::momentumYBalanceIdx] = sigma_n_normal[1];
                values[Indices::momentumZBalanceIdx] = sigma_n_normal[2];
            }

        }
        else { 
            if (isInlet_(globalPos) || isOutlet_(globalPos))
                values[Indices::conti0EqIdx] = this->faceVelocity(element, fvGeometry, scvf) 
                    * liquidDensity_ * scvf.unitOuterNormal(); // do nothing for inlet/outlet mass flux (this is done by coupling with the velocity).
            else
                 values[Indices::conti0EqIdx] = 0.0; // set mass flux to zero on bubble and walls.
        }
        return values;
    }

    template<class ScvOrScvf>
    Scalar density(const Element&,
                   const FVElementGeometry&,
                   const ScvOrScvf&,
                   const bool isPreviousTimeStep = false) const
    {
        return liquidDensity_;
    }

    template<class ScvOrScvf>
    Scalar effectiveViscosity(const Element&,
                              const FVElementGeometry&,
                              const ScvOrScvf&) const
    {
        return viscosity_;
    }

private:
    bool isInlet_(const GlobalPosition& globalPos) const
    { return globalPos[2] > this->gridGeometry().bBoxMax()[2] - eps_; }

    bool isOutlet_(const GlobalPosition& globalPos) const
    { return globalPos[2] < this->gridGeometry().bBoxMin()[2] + eps_; }

    bool isBubble_(const GlobalPosition& globalPos) const
    {
        return std::sqrt((globalPos[0]-cx)*(globalPos[0]-cx) +
                        (globalPos[1]-cy)*(globalPos[1]-cy) +
                        (globalPos[2]-cz)*(globalPos[2]-cz)) < bubbleRadius_ + eps_;
    }

    static constexpr Scalar eps_ = 1e-12;
    Scalar liquidDensity_, viscosity_, gForce_, deltaP_, surfaceTension_, bubbleVelocity_, bubblePressure_;
    Scalar cx, cy, cz, bubbleRadius_, bubbleDensity_;
    bool velocityWalls_;
    std::array<Scalar, dimWorld> domainSize_;
};

} // end namespace Dumux

#endif
