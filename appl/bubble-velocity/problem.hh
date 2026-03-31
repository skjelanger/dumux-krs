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
        liquidDensity_ = getParam<Scalar>("Component.LiquidDensity");
        gasDensity_ = getParam<Scalar>("Component.GasDensity");
        liquidViscosity_ = getParam<Scalar>("Component.LiquidDynamicViscosity");
        gForce_ = getParam<Scalar>("Problem.gForce");
        bubbleRadius_ = getParam<Scalar>("Problem.BubbleRadius");
        surfaceTension_ = getParam<Scalar>("Component.SurfaceTension");
        drivingPressure_ = getParam<Scalar>("Problem.DrivingPressure");
        pressureCorrection_ = getParam<Scalar>("Problem.PressureCorrection");
        eps_ = getParam<Scalar>("Problem.Epsilon", 1e-9);
        velocityWalls_ = getParam<bool>("Problem.VelocityWalls", false);
        quarterized_ = getParam<bool>("Problem.EnableQuarterization");

        if (getParam<bool>("Problem.ConvergeFlux"))
            drivingPressure_ = 0.0;

        for (int i = 0; i < dimWorld; ++i)
            domainSize_[i] = gridGeometry->bBoxMax()[i] -  gridGeometry->bBoxMin()[i];

        if (std::abs(domainSize_[1] - domainSize_[0]) > eps_) { std::cout << "\nERROR! THROAT IS NOT SQUARE! \n"; }

        bubbleVolumeAnalytical_ = analyticalBubbleVolume_(); 
        bubbleAreaAnalytical_ = analyticalBubbleArea_();
        bubbleVolumeMesh_ = computeBubbleVolumeMesh_();
        bubbleAreaMesh_ = computeBubbleAreaMesh_();
        domainVolume_ = computeDomainVolume_();
        meshVolume_ = computeMeshVolume_();

        std::cout << "\n[Volume checks]\nDomain volume: " << domainVolume_ << " m^3.\n"
                  << "Analytical bubble volume: " << bubbleVolumeAnalytical_ << " m^3.\n"
                  << "Mesh bubble volume: " << bubbleVolumeMesh_ << " m^3.\n"
                  << "Mesh (liquid) volume: " << meshVolume_ << " m^3.\n"
                  << "  bubble volume deviation: " << std::abs(bubbleVolumeAnalytical_ - bubbleVolumeMesh_)<< " m^3.\n"
                  << "  mesh volume deviation: " << std::abs((domainVolume_-bubbleVolumeMesh_) - meshVolume_)<< " m^3.\n"
                  << "Analytical bubble area: " << bubbleAreaAnalytical_ << " m^2.\n"
                  << "Mesh bubble area: " << bubbleAreaMesh_ << " m^2.\n\n";
                
        const auto waterMass = meshVolume_ * liquidDensity_;
        const auto bubbleBuoyancy = (liquidDensity_ - gasDensity_) * bubbleVolumeMesh_ * gForce_ * 9.81;
        hydrostaticPressure_ = (waterMass * 9.81 * gForce_ / (domainSize_[0] * domainSize_[1])); //OR liquidDensity_ * domainSize_[2] * 9.81 * gForce_;
        pressureGradient_ = hydrostaticPressure_ - drivingPressure_ + pressureCorrection_; // Defined as the pressure at the bottom, relative to the top.
        gravity_ = {0.0, 0.0, -9.81 *gForce_};

        // geometry center points
        cx = domainSize_[0];
        cy = domainSize_[1];
        cz = domainSize_[2] * 0.5;

        if (!quarterized_) {
            cx *= 0.5;
            cy *= 0.5;
        }

        // geometry factors
        const auto throatArea = domainSize_[0] * domainSize_[1];
        const auto bubbleCrossArea = M_PI * std::min(bubbleRadius_, domainSize_[0]/2) * std::min(bubbleRadius_, domainSize_[1]/2);

        // hadamard rybzynski velocity
        hadamardVelocity_ = (2.0/3.0)*bubbleRadius_*bubbleRadius_ * gForce_ * (-9.81) * (liquidDensity_-gasDensity_)/(liquidViscosity_);

        // poiseuille throat conductance
        poiseuilleConductance_ = (0.5623 * throatArea * throatArea)/(16*liquidViscosity_*domainSize_[2]);
        const auto maximumWaterVelocity = -poiseuilleConductance_ * pressureGradient_ / throatArea;

        // Set our own model velocity as the initial wall velocity. The HR relation could also be used.

        const auto gravityVelocity = std::pow(1-(bubbleVolumeMesh_/domainVolume_), 5.899) * hadamardVelocity_;
        const auto pressureVelocity = std::exp(-std::pow(bubbleCrossArea/(throatArea*0.7852), 4.769)) * maximumWaterVelocity;

        std::cout << "[Velocity checks]\nGravity velocity: " << gravityVelocity << " m/s, pressure velocity:" << pressureVelocity << " m/s.\n"
                  << "Initial wall velocity guess (model): " << gravityVelocity + pressureVelocity << " m/s.\n"
                  << "Hadamard-Rybzinski value: " << hadamardVelocity_ << " m/s.\n";
        wallVelocity_ = gravityVelocity + pressureVelocity;

        std::cout << "\n[Problem setup]\n";
        std::cout << "Epsilon: " << eps_ << ".\n";
        std::cout<< "Domain sizes, xmin: " << gridGeometry->bBoxMin()[0] << ", xmax: " << gridGeometry->bBoxMax()[0] 
            << ", ymin: " << gridGeometry->bBoxMin()[1] << ", ymax: " << gridGeometry->bBoxMax()[1]
            << ", zmin: " << gridGeometry->bBoxMin()[2] << ", zmax: " << gridGeometry->bBoxMax()[2] << "\n";
        std::cout << "Driving pressure: " << drivingPressure_ << " Pa, potential" << pressureGradient_  << " Pa. gForce "<< gForce_ << ".\n";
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
                values.setAllNeumann();
            // TODO: Do we need this else catch?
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
                const Scalar pB = isBottom_(globalPos) ? pressureGradient_ : 0.0;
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
        Scalar p  = this->pressure(element, fvGeometry, scvf); //TODO: this line is giving a compile warning...

        auto symGradV = gradV + getTransposed(gradV);
        auto sigmaN  = p * n - mu * mv(symGradV, n); // sigma · n

        return sigmaN;
    }

        /*!
     * \brief Returns the acceleration due to gravity.
     *
     * If the <tt>Problem.EnableGravity</tt> parameter is true, this means
     * \f$\boldsymbol{g} = ( 0,\dots,\ -9.81)^T \f$, else \f$\boldsymbol{g} = ( 0,\dots, 0)^T \f$
     */
    const Dune::FieldVector<Scalar, dimWorld>& gravity() const
    { return gravity_; }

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
    { return liquidViscosity_; }

    Scalar throatArea() const
    {
        return domainSize_[0] * domainSize_[1];
    }

    Scalar domainVolume() const { return domainVolume_; }
    Scalar bubbleVolumeMesh() const { return bubbleVolumeMesh_; }
    Scalar bubbleAreaMesh() const { return bubbleAreaMesh_; }
    Scalar bubbleVolumeAnalytical() const { return bubbleVolumeAnalytical_; }
    Scalar bubbleAreaAnalytical() const { return bubbleAreaAnalytical_; }

    void setWallVelocity(Scalar uz) { wallVelocity_ = uz; }
    void setPressureGradient(Scalar p) { pressureGradient_ = p; }

    Scalar wallVelocity() const { return wallVelocity_; }
    Scalar hadamardVelocity() const { return hadamardVelocity_; }
    Scalar poiseuilleConductance() const { return poiseuilleConductance_; }
    Scalar liquidDensity() const { return liquidDensity_; }
    Scalar gasDensity() const { return gasDensity_; }
    Scalar bubbleRadius() const { return bubbleRadius_; }
    Scalar gravityAcceleration() const { return -9.81 * gForce_; }
    Scalar domainLengthZ() const { return domainSize_[2]; }
    Scalar domainArea() const {return domainSize_[0] * domainSize_[1]; } 
    Scalar drivingPressure() const { return drivingPressure_; }
    Scalar pressureCorrection() const { return pressureCorrection_; }
    Scalar pressureGradient() const { return pressureGradient_; }

    bool isQuarterized() const { return quarterized_; }
    bool isBubble(const GlobalPosition& globalPos) const { return isBubble_(globalPos); }
    bool isBottom(const GlobalPosition& globalPos) const { return isBottom_(globalPos); }
    bool isTop(const GlobalPosition& globalPos) const { return isTop_(globalPos); }
    bool isWall(const GlobalPosition& globalPos) const { return isWall_(globalPos); }
    bool isSymmetryPlane(const GlobalPosition& globalPos) const { return isSymmetryPlane_(globalPos); }

private:
    Scalar computeDomainVolume_() const
    {
        return domainSize_[0] * domainSize_[1] * domainSize_[2];
    }

    Scalar computeMeshVolume_() const
    {
        Scalar V_local = 0.0;
        for (const auto& e : elements(this->gridGeometry().gridView()))
            V_local += e.geometry().volume();

        return this->gridGeometry().gridView().comm().sum(V_local);
    }

    Scalar computeBubbleVolumeMesh_() const
    {
        return computeDomainVolume_() - computeMeshVolume_();
    }

    Scalar computeBubbleAreaMesh_() const
    {
        Scalar A_local = 0.0;
        auto fvGeometry = localView(this->gridGeometry());

        for (const auto& element : elements(this->gridGeometry().gridView()))
        {
            fvGeometry.bind(element);

            for (const auto& scvf : scvfs(fvGeometry))
            {
                if (!scvf.boundary())
                    continue;

                if (!isBubble_(scvf.ipGlobal()))
                    continue;

                A_local += scvf.area();
            }
        }

        return this->gridGeometry().gridView().comm().sum(A_local);
    }

    Scalar analyticalBubbleVolume_() const
    {
        const Scalar r = bubbleRadius_;
        Scalar volume = (4.0/3.0) * M_PI * r*r*r;

        if (quarterized_) { volume /= 4.0; }

        return volume;
    }

    Scalar analyticalBubbleArea_() const
    {
        const Scalar r = bubbleRadius_;
        Scalar area = 4.0 * M_PI * r*r;

        if (quarterized_) { area /= 4.0;  }

        return area;
    }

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
        return ((xmin && !ymax) || (ymin && !xmax));
    }

    bool isBubble_(const GlobalPosition& globalPos) const
    {
        if (isWall_(globalPos) || isTop_(globalPos) || isBottom_(globalPos))
            return false;
        else
            return true;
    }

    Scalar eps_;
    Scalar liquidDensity_, liquidViscosity_, surfaceTension_;
    Scalar gForce_, pressureGradient_, drivingPressure_, hydrostaticPressure_, pressureCorrection_;
    Scalar cx, cy, cz;
    Scalar bubbleRadius_, gasDensity_;
    Scalar bubbleVolumeMesh_, bubbleAreaMesh_, bubbleVolumeAnalytical_, bubbleAreaAnalytical_, domainVolume_, meshVolume_;
    Scalar wallVelocity_, hadamardVelocity_ ;
    Scalar poiseuilleConductance_;
    bool velocityWalls_, quarterized_;
    std::array<Scalar, dimWorld> domainSize_;
    Dune::FieldVector<Scalar, dimWorld> gravity_;
};

} // end namespace Dumux

#endif
