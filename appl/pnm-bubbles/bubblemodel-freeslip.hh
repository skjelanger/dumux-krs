// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later

/*!
 * \file
 * \brief Provisional free-slip closure relations for bubbles in square throats.
 *
 * \details Provides the pressure, conductance, advection, and buoyancy
 * closures selected by the common bubble-model interface for free-slip
 * surfaces. 
 * This model is still INCOMPLETE and should not yet be treated as
 * a validated alternative to the no-slip closure.
 */
#ifndef DUMUX_HYBRID_PNM_BUBBLE_MODEL_FREE_SLIP_KRS_HH
#define DUMUX_HYBRID_PNM_BUBBLE_MODEL_FREE_SLIP_KRS_HH

#include <cmath>

#include <dune/common/exceptions.hh>

// TODO: THE ENTIRE FREE SLIP MODEL MUST BE IMPLEMENTED!
namespace Dumux::BubbleModel::FreeSlip {

template<class Scalar>
Scalar viscousPressure(Scalar bubbleRadius, Scalar throatRadius, Scalar bubbleVelocity, Scalar liquidDynamicViscosity)
{
    if ( bubbleRadius <= 0.0 || throatRadius <= 0.0 || liquidDynamicViscosity <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::viscousPressure: invalid input.");

    if (bubbleVelocity == 0.0)
        return 0.0;

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar bubbleCurvatureRadius = BubbleModel::curvatureRadius(bubbleRadius, throatRadius);
    const Scalar x = 0.5*bubbleLength/throatRadius;
    const Scalar xxc = x/0.99;

    Scalar pressureFactor = 0.0;

    if (x <= 0.99)
    {
        pressureFactor = 116.9779 * std::exp(8.1120 *(xxc-1));
    }
    else
    {
        pressureFactor = 116.9779 + 348.5747 * std::pow(xxc-1, 0.6396);
    }

    const Scalar scale = bubbleLength * bubbleVelocity * liquidDynamicViscosity / (bubbleCurvatureRadius * bubbleCurvatureRadius);

    return pressureFactor*scale;
}


template<class Scalar>
Scalar conductanceRatio(Scalar bubbleRadius, Scalar throatRadius, Scalar throatLength)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0 || throatLength <= 0.0)
    {
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::conductanceRatio: invalid input.");
    }

    // Low-branch parameters.
    constexpr double yCut = 0.4461;
    constexpr double deltaY = 0.1624;
    constexpr double pLow = 35.9034;

    // High-branch parameters.
    constexpr double BHigh = 17.7571;
    constexpr double nHigh = 0.5313;

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar bubbleCurvatureRadius = BubbleModel::curvatureRadius(bubbleRadius, throatRadius);
    const Scalar x = 0.5*bubbleLength/throatRadius;
    const Scalar xxc = x/0.99;

    Scalar normalizedConductance = 0.0;

    if (x <= 0.99)
    {
        normalizedConductance = yCut + deltaY * (1.0 - std::pow(xxc, pLow));
    }
    else
    {
        const Scalar base = 1.0 + BHigh * (xxc - 1.0);

        if (base <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::conductanceRatio: invalid fitted power-law base.");

        normalizedConductance = yCut/std::pow(base, nHigh);
    }


    const Scalar curvatureScale = std::pow(bubbleCurvatureRadius / (0.5*bubbleLength), -1.0);
    const Scalar aspectScale = std::pow( throatRadius/throatLength, -1.0/3.0);
    const Scalar result = curvatureScale * aspectScale * normalizedConductance;

    if (!std::isfinite(result) || result <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::conductanceRatio: calculated conductance ratio is invalid.");

    return result;
}


template<class Scalar>
Scalar advectionVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar waterVelocity)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::advectionVelocity: invalid input.");

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar x = 0.5*bubbleLength/throatRadius;
    const Scalar xxc = x/0.99;

    Scalar factor = 0.0;

    if (x <= 0.99)
    {
        constexpr double y0 = 2.07917;
        constexpr double A = 0.1756;
        constexpr double p = 4.8053;
        constexpr double q = 2.9126;

        factor = y0 / std::pow(1.0 + A*std::pow(xxc, p),q
    );
    }
    else
    {
        constexpr double yCut = 1.2977;
        constexpr double alpha = 0.8346;
        constexpr double lambda = 0.2357;
        constexpr double n = 0.5907;

        const Scalar shiftedCoordinate = (xxc - 1.0)/lambda;

        if (shiftedCoordinate < 0.0)
            DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::advectionVelocity: invalid shifted high-branch coordinate.");

        const Scalar decay = std::exp(-std::pow(shiftedCoordinate, n));

        factor = yCut * (alpha + (1.0 - alpha)*decay);
    }

    return factor*waterVelocity;
}


template<class Scalar>
Scalar buoyancyVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar g, Scalar drho_, Scalar muL_, Scalar muG_)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::buoyancy: invalid input.");

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius );
    const Scalar x = 0.5*bubbleLength/throatRadius;
    Scalar factor = 0.0;
    Scalar xxc = x / 0.99;

    if (x <= 0.99)
    {
        factor = 0.9212 * std::exp(-(0.6404 * xxc) - 3.5434 * xxc * xxc * xxc);
    }
    else
    {
        const Scalar base = 1.0 + 5.9714 * (xxc - 1.0);

        if (base <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "BubbleModel::FreeSlip::buoyancyVelocity: invalid fitted power-law base.");

        factor = 0.01403 / std::pow(base, 1.4731);
    }
    
    const Scalar HRratio = (muL_ + muG_) / (2.0*muL_ + 3.0*muG_);
    const Scalar hadamardRybczynskiVelocity = (2.0/3.0) * (bubbleRadius*bubbleRadius * g * drho_ / muL_) * HRratio;

    return factor*hadamardRybczynskiVelocity;
}

} // namespace Dumux::BubbleModel::FreeSlip

#endif
