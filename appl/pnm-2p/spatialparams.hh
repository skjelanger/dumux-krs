// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 * \ingroup PoreNetworkModels
 * \ingroup SpatialParameters
 * \brief Spatial parameters for an isothermal 2p pore-network model
 */
#ifndef DUMUX_PNM_2P_DRAINAGE_SPATIAL_PARAMS_HH_KRS
#define DUMUX_PNM_2P_DRAINAGE_SPATIAL_PARAMS_HH_KRS

#include <dumux/porenetwork/2p/spatialparams.hh>

namespace Dumux::PoreNetwork {

template<class GridGeometry, class Scalar, class MaterialLawT>
class TwoPDrainageSpatialParams
: public TwoPSpatialParams<GridGeometry, Scalar, MaterialLawT, TwoPDrainageSpatialParams<GridGeometry, Scalar, MaterialLawT>>
{
    using ParentType = TwoPSpatialParams<GridGeometry, Scalar, MaterialLawT, TwoPDrainageSpatialParams<GridGeometry, Scalar, MaterialLawT>>;

    using GridView = typename GridGeometry::GridView;
    using Element = typename GridView::template Codim<0>::Entity;
    using FVElementGeometry = typename GridGeometry::LocalView;
    using SubControlVolume = typename GridGeometry::SubControlVolume;
    using GlobalPosition = typename Element::Geometry::GlobalCoordinate;
    using GravityVector = Dune::FieldVector<Scalar, GridView::dimensionworld>;

public:
    using PermeabilityType = Scalar;
    using ParentType::ParentType;

    TwoPDrainageSpatialParams(std::shared_ptr<const GridGeometry> gridGeometry)
    : ParentType(gridGeometry)
    , gravity_(0.0)
    {
        temperature_ = getParam<Scalar>("SpatialParams.Temperature", 283.15);
        gamma_ = getParam<Scalar>("SpatialParams.SurfaceTension", 0.0725); // default to surface tension of water/air
        theta_ = getParam<Scalar>("SpatialParams.ContactAngle", 0.0);
        omega_ = getParam<Scalar>("Problem.Omega", 100.0);
        currentTime_ = 0.0; 
        currentStep_ = 0;
        std::cout << "[TwoPDrainageSpatialParams] custom gravity active, Omega=" << omega_ << "\n";
    }

    //! \brief Function for defining the temperature
    Scalar temperatureAtPos(const GlobalPosition& globalPos) const
    { return temperature_; }

    //! \brief Function for defining the wetting phase
    template<class FluidSystem>
    int wettingPhaseAtPos(const GlobalPosition& globalPos) const
    { return FluidSystem::phase0Idx; }

    //! \brief Function for defining the contact angle
    Scalar contactAngleAtPos(const GlobalPosition& globalPos) const
    { return theta_; }

    //! \brief Function for defining the surface tension
    Scalar surfaceTensionAtPos(const GlobalPosition& globalPos) const
    { return gamma_; }

    /*!
     * \brief Returns the acceleration due to gravity \f$\mathrm{[m/s^2]}\f$.
     *
     * The default behaviour is a constant gravity vector;
     * if the <tt>Problem.EnableGravity</tt> parameter is true,
     * \f$\boldsymbol{g} = ( 0,\dots,\ -9.81)^T \f$,
     * else \f$\boldsymbol{g} = ( 0,\dots, 0)^T \f$.
     *
     * \param pos the spatial position at which to evaluate the gravity vector
     */
    const GravityVector& gravity(const GlobalPosition& pos) const
    { 
        gravity_ = GravityVector(0.0);

        // add centrifugal: a = ω² (x, y, 0) for rotation about z-axis
        const Scalar w2 = omega_ ;
        const Scalar timescale = std::min(0.1+ currentStep_ / 20.0, 1.0);
        gravity_[0] += std::min (timescale * w2 * 9.81, timescale * w2 *9.81);
        gravity_[1] += 0.0; 
        gravity_[2] += 0.0; // -9.81;
        return gravity_;
    }

    void setTime(Scalar t) { currentTime_ = t; }
    void setStepIndex(int stepIdx) { currentStep_ = stepIdx; }

private:
    Scalar temperature_;
    Scalar gamma_;
    Scalar theta_;
    Scalar omega_;
    Scalar currentTime_;
    int currentStep_;
    mutable GravityVector gravity_;
};
} // end namespace Dumux::PoreNetwork

#endif
