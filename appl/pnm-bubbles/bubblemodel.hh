// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later

/*!
 * \file
 * \brief Common geometry and runtime interface for the bubble closures.
 */
#ifndef DUMUX_PNM_BUBBLE_MODEL_KRS_HH
#define DUMUX_PNM_BUBBLE_MODEL_KRS_HH

#include <cmath>
#include <string>

#include <dune/common/exceptions.hh>

#include <dumux/common/parameters.hh>

namespace Dumux::BubbleModel {

enum class SlipCondition
{
    freeSlip,
    noSlip
};


// Runtime model selection.
// The parameter is read once and then cached.
inline SlipCondition slipCondition()
{
    static const SlipCondition condition = []() -> SlipCondition
    {
        const auto name = Dumux::getParam<std::string>("BubbleModel.SlipCondition");

        if (name == "FreeSlip")
            return SlipCondition::freeSlip;

        if (name == "NoSlip")
            return SlipCondition::noSlip;

        DUNE_THROW(Dune::InvalidStateException, "Invalid BubbleModel.SlipCondition = '"
            << name << "'. Valid values are FreeSlip and NoSlip."
        );

        // Unreachable, but avoids compiler warnings.
        return SlipCondition::freeSlip;
    }();

    return condition;
}

// ============================================================
// Common bubble geometry
// ============================================================

template<class Scalar>
Scalar length(Scalar bubbleRadius, Scalar throatRadius)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::length: invalid input.");

    const Scalar effectiveThroatRadius = Scalar(0.99)*throatRadius; // Accounting for the filmthickness of 0.01Rt

    if (bubbleRadius <= effectiveThroatRadius)
        return 2.0*bubbleRadius;

    const Scalar x = bubbleRadius/effectiveThroatRadius;
    const Scalar factor = 1.82321196 - 3.09445091*x + 2.26890731*x*x;
    const Scalar bubbleLength = 2.0*factor*effectiveThroatRadius;

    if (bubbleLength <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::length: bubble length is zero or negative.");

    return bubbleLength;
}


// TODO: CURVATURE RADIUS WILL PROBABLY BECOME UNUSED ONCE THE FREESLIP MODEL IS UPDATED.
template<class Scalar>
Scalar curvatureRadius(Scalar bubbleRadius, Scalar throatRadius)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::curvatureRadius: invalid input.");

    const Scalar effectiveThroatRadius = 0.99*throatRadius; // Accounting for the filmthickness of 0.01Rt
    if (bubbleRadius <= effectiveThroatRadius)
        return bubbleRadius;

    const Scalar bubbleLength = length(bubbleRadius, throatRadius);
    const Scalar relativeLength = 0.5*bubbleLength/effectiveThroatRadius;
    const Scalar factor = 0.49104979 * std::pow(relativeLength, -3.5388862) + 0.50761251;
    const Scalar curvatureRadius = factor*effectiveThroatRadius;

    if (curvatureRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::curvatureRadius: curvature radius is zero or negative.");

    return curvatureRadius;
}

} // namespace Dumux::BubbleModel


// These headers are included after the common geometry functions
// because both models use BubbleModel::length() and BubbleModel::curvatureRadius().
#include "bubblemodel-freeslip.hh"
#include "bubblemodel-noslip.hh"

namespace Dumux::BubbleModel {

// ============================================================
// Public interface used by particles.hh
// ============================================================

// template<class Scalar>
// Scalar viscousPressure(Scalar bubbleRadius, Scalar throatRadius, Scalar bubbleVelocity, Scalar liquidDynamicViscosity)
// {
//     switch (slipCondition())
//     {
//         case SlipCondition::freeSlip:
//             return FreeSlip::viscousPressure(bubbleRadius, throatRadius, bubbleVelocity, liquidDynamicViscosity);

//         case SlipCondition::noSlip:
//             return NoSlip::viscousPressure( bubbleRadius, throatRadius, bubbleVelocity, liquidDynamicViscosity);
//     }
//     DUNE_THROW(Dune::InvalidStateException, "BubbleModel::viscousPressure: invalid slip condition.");
// }

// template<class Scalar>
// Scalar conductanceRatio( Scalar bubbleRadius, Scalar throatRadius, Scalar throatLength)
// {
//     switch (slipCondition())
//     {
//         case SlipCondition::freeSlip:
//             return FreeSlip::conductanceRatio(bubbleRadius, throatRadius, throatLength);

//         case SlipCondition::noSlip:
//             return NoSlip::conductanceRatio(bubbleRadius, throatRadius, throatLength);
//     }

//     DUNE_THROW(Dune::InvalidStateException, "BubbleModel::conductanceRatio: invalid slip condition.");
// }


template<class Scalar>
Scalar advectionVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar waterVelocity)
{
    switch (slipCondition())
    {
        case SlipCondition::freeSlip:
            return FreeSlip::advectionVelocity(bubbleRadius, throatRadius, waterVelocity);

        case SlipCondition::noSlip:
            return NoSlip::advectionVelocity(bubbleRadius, throatRadius, waterVelocity);
    }

    DUNE_THROW(Dune::InvalidStateException, "BubbleModel::advectionVelocity: invalid slip condition.");
}


template<class Scalar>
Scalar buoyancyVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar g, Scalar drho_, Scalar muL_, Scalar muG_)
{
    switch (slipCondition())
    {
        case SlipCondition::freeSlip:
            return FreeSlip::buoyancyVelocity(bubbleRadius, throatRadius, g, drho_, muL_, muG_);

        case SlipCondition::noSlip:
            return NoSlip::buoyancyVelocity(bubbleRadius, throatRadius, g, drho_, muL_, muG_);
    }

    DUNE_THROW(Dune::InvalidStateException, "BubbleModel::buoyancyVelocity: invalid slip condition.");
}

} // namespace Dumux::BubbleModel

#endif
