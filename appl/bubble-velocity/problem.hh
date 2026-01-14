// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
#ifndef DUMUX_TEST_FREEFLOW_NAVIERSTOKES_3D_CHANNEL_PROBLEM_HH_KRS
#define DUMUX_TEST_FREEFLOW_NAVIERSTOKES_3D_CHANNEL_PROBLEM_HH_KRS

#include <cmath>
#include <iostream>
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
 * \brief Stokes flow in a 3D flow channel around a spherical obstacle.
 *
 * Benchmark case from
 *   Stokes solver for determining the rising velocity of a bubble in square flow channel.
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
        gasDensity_ = getParam<Scalar>("Component.GasDensity", 1.156);
        viscosity_ = getParam<Scalar>("Component.LiquidDynamicViscosity", 4.656e-4);
        gForce_ = getParam<Scalar>("Problem.gForce");
        bubbleRadius_ = getParam<Scalar>("Problem.BubbleRadius");
        surfaceTension_ = getParam<Scalar>("Component.SurfaceTension", 0.0662);
        drivingPressure_ = getParam<Scalar>("Problem.DrivingPressure", 0.0);

        velocityWalls_ = getParam<bool>("Problem.VelocityWalls", false);
        quarterized_ = getParam<bool>("Problem.EnableQuarterization");
        diceMesh_ = getParam<bool>("Problem.DiceMesh");

        for (int i = 0; i < dimWorld; ++i)
            domainSize_[i] = gridGeometry->bBoxMax()[i] -  gridGeometry->bBoxMin()[i];

        if (std::abs(domainSize_[1] - domainSize_[0]) > eps_) { std::cout << "\nERROR! THROAT IS NOT SQUARE! \n"; }
        std::cout<< "Domain sizes, xmin: " << gridGeometry->bBoxMin()[0] << ", xmax: " << gridGeometry->bBoxMax()[0] 
                            << ", ymin: " << gridGeometry->bBoxMin()[1] << ", ymax: " << gridGeometry->bBoxMax()[1]
                            << ", zmin: " << gridGeometry->bBoxMin()[2] << ", zmax: " << gridGeometry->bBoxMax()[2] << "\n";
        deltaP_ = std::abs(domainSize_[2] * liquidDensity_ * (-9.81) * gForce_) - drivingPressure_;
        
        cx = domainSize_[0];
        cy = domainSize_[1];
        cz = domainSize_[2] * 0.5;

        if (!quarterized_) {
            cx *= 0.5;
            cy *= 0.5;
        }

        bubblePressure_ = 2*surfaceTension_ / bubbleRadius_;
        hadamardVelocity_ = (1.0/3.0)*bubbleRadius_*bubbleRadius_ * gForce_ * (-9.81) * (liquidDensity_-gasDensity_)/(viscosity_);

        // originally, we set the hadamardVelocity_ as the initial wallVelociy, but we can use our own model.
        // this might give a faster convergence towards the correct result.
        const auto bubbleArea = 3.141592 * std::min(bubbleRadius_, domainSize_[0]/2) * std::min(bubbleRadius_, domainSize_[1]/2);
        const auto throatArea = domainSize_[0] * domainSize_[1];
        const auto modelVelocity = 0.86 * std::pow(1-(bubbleArea/throatArea), 3.26) * hadamardVelocity_;
        wallVelocity_ = modelVelocity;

        std::cout << "Delta P: " << deltaP_  << ". gForce "<< gForce_ << ". bubblePressure: " << bubblePressure_ << ".\n";
        std::cout << "Bubble velocity at walls: " << wallVelocity_ << ".\n";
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
            if (isWall_(globalPos))
            {
                if (isSymmetryPlane_(globalPos))
                    values.setAllNeumann();
                else
                    values.setAllDirichlet(); // Dirichlet for momentum on walls
            }
            else if (isBottom_(globalPos) || isBubble_(globalPos))
                values.setAllNeumann(); // Neumann for momentum problem on inlet and bubble
            else if (isTop_(globalPos))
            {
                // fix the velocity on top boundary if no driving pressure. Neumann if not.
                if (drivingPressure_ == 0.0) { values.setAllDirichlet(); }
                else { values.setAllNeumann(); }
            }
            // TODO: Should there be an else catch here??
            else
                values.setAllDirichlet();
        }
        else {
            values.setNeumann(Indices::conti0EqIdx); // Neumann for mass eq on all boundaries.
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
            if (velocityWalls_ ) // removed  && !isBubble(globalPos) as it should never really happen
                values[2] = wallVelocity_; // fixed z-velocity on walls and top boundary           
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
        auto n = scvf.unitOuterNormal();

        if constexpr (ParentType::isMomentumProblem()){
            if (isBottom_(globalPos) || isTop_(globalPos))
            {
                const Scalar pB = isBottom_(globalPos) ? deltaP_ + 1e5 : 1e5;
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
                
                // gradV dissapear at the inlet and outlet, enforcing flow normal to the surface (no spray)
                auto symGradV = getTransposed(gradV);
                auto sigmaN  = pB * n - mu * mv(symGradV, n); // sigma · n

                values[Indices::momentumXBalanceIdx] = sigmaN[0];
                values[Indices::momentumYBalanceIdx] = sigmaN[1];
                values[Indices::momentumZBalanceIdx] = sigmaN[2];

            }
            else if (!isBubble_(globalPos) && !isSymmetryPlane_(globalPos))
            {
                return values;
            }
            else if (isBubble_(globalPos) || isSymmetryPlane_(globalPos))
            {
                auto sigmaN = bubbleTraction(element, fvGeometry, elemVolVars, elemFluxVarsCache, scvf);

                // project onto the normal: (n * sigma_n) * n
                auto normalStress = n * sigmaN;    // scalar
                auto sigma_n_normal = normalStress * n;     // vector

                values[Indices::momentumXBalanceIdx] = sigma_n_normal[0];
                values[Indices::momentumYBalanceIdx] = sigma_n_normal[1];
                values[Indices::momentumZBalanceIdx] = sigma_n_normal[2];
            }

        }
        else { 
            if (isBottom_(globalPos) || isTop_(globalPos))
                // do nothing for inlet/outlet mass flux (this is done by coupling with the velocity).
                values[Indices::conti0EqIdx] = this->faceVelocity(element, fvGeometry, scvf) * liquidDensity_ * n; 
            else
                // set mass flux to zero on bubble and walls.
                 values[Indices::conti0EqIdx] = 0.0; 
        }
        return values;
    }

    template<class ElementVolumeVariables, class ElementFluxVariablesCache>
    VelocityVector bubbleTraction(const Element& element,
                                const FVElementGeometry& fvGeometry,
                                const ElementVolumeVariables& elemVolVars,
                                const ElementFluxVariablesCache& elemFluxVarsCache,
                                const SubControlVolumeFace& scvf) const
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

        auto symGradV = gradV + getTransposed(gradV);
        auto sigmaN  = p * n - mu * mv(symGradV, n); // sigma · n

        return sigmaN;
    }

    template<class ScvOrScvf>
    Scalar density(const Element&,
                   const FVElementGeometry&,
                   const ScvOrScvf&,
                   const bool isPreviousTimeStep = false) const
    { return liquidDensity_; }

    template<class ScvOrScvf>
    Scalar effectiveViscosity(const Element&,
                              const FVElementGeometry&,
                              const ScvOrScvf&) const
    { return viscosity_; }

    void setWallVelocity(Scalar uz) { wallVelocity_ = uz; }

    Scalar wallVelocity() const { return wallVelocity_; }
    Scalar hadamardVelocity() const { return hadamardVelocity_; }
    Scalar liquidDensity() const { return liquidDensity_; }
    Scalar gasDensity() const { return gasDensity_; }
    Scalar bubbleRadius() const { return bubbleRadius_; }
    Scalar gravityAcceleration() const { return -9.81 * gForce_; }
    Scalar domainLengthZ() const { return domainSize_[2]; }
    Scalar domainLengthX() const { return domainSize_[0];  }
    Scalar domainArea() const {return domainSize_[0] * domainSize_[1]; } 
    Scalar drivingPressure() const { return drivingPressure_; }

    bool isQuarterized() const { return quarterized_; }
    bool isBubble(const GlobalPosition& globalPos) const { return isBubble_(globalPos); }
    bool isBottom(const GlobalPosition& globalPos) const { return isBottom_(globalPos); }
    bool isTop(const GlobalPosition& globalPos) const { return isTop_(globalPos); }
    bool isWall(const GlobalPosition& globalPos) const { return isWall_(globalPos); }
    bool isSymmetryPlane(const GlobalPosition& globalPos) const { return isSymmetryPlane_(globalPos); }

private:
    bool isBottom_(const GlobalPosition& globalPos) const
    { return globalPos[2] < this->gridGeometry().bBoxMin()[2] + eps_; }

    bool isTop_(const GlobalPosition& globalPos) const
    { return globalPos[2] > this->gridGeometry().bBoxMax()[2] - eps_; }

    bool isWall_(const GlobalPosition& globalPos) const
    { 
        bool xmax = globalPos[0] > this->gridGeometry().bBoxMax()[0] - eps_;
        bool xmin = globalPos[0] < this->gridGeometry().bBoxMin()[0] + eps_;
        bool ymax = globalPos[1] > this->gridGeometry().bBoxMax()[1] - eps_; 
        bool ymin = globalPos[1] < this->gridGeometry().bBoxMin()[1] + eps_;
        return (xmin || ymin || xmax || ymax);
    }

    bool isSymmetryPlane_(const GlobalPosition& globalPos) const
    { 
        if (!quarterized_) return false;
        bool xmax = globalPos[0] > this->gridGeometry().bBoxMax()[0] - eps_;
        bool xmin = globalPos[0] < this->gridGeometry().bBoxMin()[0] + eps_;
        bool ymax = globalPos[1] > this->gridGeometry().bBoxMax()[1] - eps_; 
        bool ymin = globalPos[1] < this->gridGeometry().bBoxMin()[1] + eps_;
        return ((xmax && !ymin) || (ymax && !xmin));
    }

    static inline double sdSphere(double px, double py, double pz, double r)
    {
        return std::sqrt(px*px + py*py + pz*pz) - r;
    }

    static inline double sdBox(double px, double py, double pz,
                            double bx, double by, double bz) // b = half extents
    {
        const double qx = std::abs(px) - bx;
        const double qy = std::abs(py) - by;
        const double qz = std::abs(pz) - bz;

        const double qx0 = std::max(qx, 0.0);
        const double qy0 = std::max(qy, 0.0);
        const double qz0 = std::max(qz, 0.0);

        const double outside = std::sqrt(qx0*qx0 + qy0*qy0 + qz0*qz0);
        const double inside  = std::min(std::max(qx, std::max(qy, qz)), 0.0);
        return outside + inside;
    }

    static inline double opSmoothUnion(double d1, double d2, double k)
    {
        k *= 4.0;
        const double h = std::max(k - std::abs(d1 - d2), 0.0);
        return std::min(d1, d2) - (h*h) * 0.25 / k;
    }

    static inline double opSmoothIntersection(double d1, double d2, double k)
    {
        return -opSmoothUnion(-d1, -d2, k);
    }

    bool isBubble_(const GlobalPosition& globalPos) const
    {
        if (isWall_(globalPos) || isTop_(globalPos) || isBottom_(globalPos))
            return false;

        if (!diceMesh_)
            return std::sqrt((globalPos[0]-cx)*(globalPos[0]-cx) +
                        (globalPos[1]-cy)*(globalPos[1]-cy) +
                        (globalPos[2]-cz)*(globalPos[2]-cz)) < bubbleRadius_ + eps_;

        // world -> local coordinates centered like in your CGAL code
        const double px = globalPos[0] - cx;
        const double py = globalPos[1] - cy;
        const double pz = globalPos[2] - cz;

        // These must match your CGAL params:
        const double sphereR  = bubbleRadius_;
        const double t_wall   = 1e-6;      // like Params::t_wall
        const double smooth_k = 0.5e-6;    // like Params::smooth_k

        const double bx = 0.5*domainSize_[0];
        const double by = 0.5*domainSize_[1];
        const double bz = 0.5*domainSize_[2];

        const double dSphere   = sdSphere(px, py, pz, sphereR);

        // carve box = outer box shrunk by t_wall
        const double dCarveBox = sdBox(px, py, pz, bx - t_wall, by - t_wall, bz - t_wall);

        // bubble region used in subtraction
        const double dIntersect = opSmoothIntersection(dSphere, dCarveBox, smooth_k);

        // inside bubble void if negative
        return dIntersect < eps_;
    }

    static constexpr Scalar eps_ = 1e-09;
    Scalar liquidDensity_, viscosity_, surfaceTension_;
    Scalar gForce_, deltaP_, drivingPressure_;
    Scalar cx, cy, cz;
    Scalar bubblePressure_, bubbleRadius_, gasDensity_;
    Scalar wallVelocity_, hadamardVelocity_ ;
    bool velocityWalls_, quarterized_, diceMesh_;
    std::array<Scalar, dimWorld> domainSize_;
};

} // end namespace Dumux

#endif
