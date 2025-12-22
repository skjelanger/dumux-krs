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
#ifndef DUMUX_PNM_2P_DRAINAGE_SPATIAL_PARAMS_HH_PNM_BUBBLE_KRS
#define DUMUX_PNM_2P_DRAINAGE_SPATIAL_PARAMS_HH_PNM_BUBBLE_KRS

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
    {
        temperature_ = getParam<Scalar>("SpatialParams.Temperature", 283.15);
        gamma_ = getParam<Scalar>("SpatialParams.SurfaceTension", 0.0725); // default to surface tension of water/air
        theta_ = getParam<Scalar>("SpatialParams.ContactAngle", 0.0);
        rpm_ = getParam<Scalar>("Problem.RPM", 1000.0);
        axisX_ = getParam<Scalar>("Problem.SpinAxisX", 0.0);
        axisY_ = getParam<Scalar>("Problem.SpinAxisY", 0.0);
        gForce_ = getParam<Scalar>("Problem.GForce", 1.0);
        omega_  = (2.0 * 3.14159265 * rpm_) / 60.0;
        omega2_ = omega_ * omega_;
        std::cout << "\n[TwoPDrainageSpatialParams] custom body force active, RPM=" << rpm_
                  << ", omega=" << omega_ << " rad/s\n";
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
     * \brief Returns the acceleration due to gravity and centripetal forces \f$\mathrm{[m/s^2]}\f$.
     *
     * The gravity is enable if the <tt>Problem.EnableGravity</tt> parameter is true,
     * gravity acceleration \f$\boldsymbol{g} = ( 0,\dots,\ -9.81)^T \f$,
     * centripetal acceleration \f$\boldsymbol{a} = ( \omega^2 (\vec x - x_0),\omega^2 (\vec y - y_0), 0)^T \f$.
     * where \f$ x_0 \f$ and \f$ y_0 \f$ is the offset in the xy-plane from the axis of rotation.
     *
     * \param pos the spatial position at which to evaluate the gravity vector
     */
    const GravityVector gravity(const GlobalPosition& pos) const
    { 
        auto gravity = GravityVector(0.0);
        gravity[0] = 0.0; // omega2_ * (pos[0] - axisX_);
        gravity[1] = 0.0; //omega2_ * (pos[1] - axisY_); 
        gravity[2] = -9.81 * gForce_;
        return gravity;
    }

private:
    Scalar temperature_;
    Scalar gamma_;
    Scalar theta_;
    Scalar rpm_;
    Scalar axisX_;
    Scalar axisY_;
    Scalar omega_;
    Scalar omega2_;
    Scalar gForce_;
};
} // end namespace Dumux::PoreNetwork

#endif
