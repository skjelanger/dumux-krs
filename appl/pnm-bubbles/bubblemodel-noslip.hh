// bubblemodel-noslip.hh
#ifndef DUMUX_PNM_BUBBLE_MODEL_NO_SLIP_KRS_HH
#define DUMUX_PNM_BUBBLE_MODEL_NO_SLIP_KRS_HH

#include <cmath>

#include <dune/common/exceptions.hh>

namespace Dumux::BubbleModel::NoSlip {

template<class Scalar>
Scalar viscousPressure(Scalar bubbleRadius, Scalar throatRadius, Scalar bubbleVelocity, Scalar liquidDynamicViscosity)
{
    if ( bubbleRadius <= 0.0 || throatRadius <= 0.0 || liquidDynamicViscosity <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::viscousPressure: invalid input.");

    if (bubbleVelocity == 0.0)
        return 0.0;

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar bubbleCurvatureRadius = BubbleModel::curvatureRadius(bubbleRadius, throatRadius);
    const Scalar x = 0.5*bubbleLength/throatRadius;
    const Scalar xxc = x/0.99;

    Scalar pressureFactor = 0.0;

    if (x < 0.99)
    {
        pressureFactor = 347.3679 * std::exp(8.7187 *(xxc-1));
    }
    else
    {
        pressureFactor = 347.3679 + 1062.2212 * std::pow(xxc-1, 0.7609);
    }

    const Scalar scale = bubbleLength * bubbleVelocity * liquidDynamicViscosity / (bubbleCurvatureRadius * bubbleCurvatureRadius);

    return pressureFactor*scale;
}

template<class Scalar>
Scalar conductanceRatio(Scalar bubbleRadius, Scalar throatRadius, Scalar throatLength)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0 || throatLength <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::conductanceRatio: invalid input.");

    // low branch:  y_cut + delta_y * (1 - (x/x_c)^p)
    constexpr double yCut = 0.2446;
    constexpr double deltaY = 0.3390;
    constexpr double pLow = 9.5200;

    // high branch: y_cut / (1 + B * (x/x_c - 1))^n
    constexpr double B = 241.461;
    constexpr double nHigh = 0.3167;

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar x = 0.5*bubbleLength/throatRadius;
    const Scalar xxc = x/0.99;

    Scalar normalizedConductance = 0.0;

    if (x < 0.99)
    {
        normalizedConductance = yCut + deltaY * (1.0 - std::pow(xxc, pLow));
    }
    else
    {
        const Scalar base = 1.0 + B * (xxc - 1.0);

        if (base <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::conductanceRatio: invalid fitted power-law base.");

        normalizedConductance = yCut / std::pow(base, nHigh);
    }

    const Scalar aspectScale = std::pow( throatRadius/throatLength, -1.0/3.0);
    const Scalar result = aspectScale * normalizedConductance;

    if (!std::isfinite(result) || result <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::conductanceRatio: calculated conductance ratio is invalid.");

    return result;
}


template<class Scalar>
Scalar advectionVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar waterVelocity)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::advectionVelocity: invalid input.");

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar x = 0.5*bubbleLength/throatRadius;
    const Scalar xxc = x/0.99;

    Scalar factor = 0.0;

    if (x < 0.99)
    {
        constexpr double yCut = 1.1507;
        constexpr double deltaY = 0.9372;
        constexpr double p = 1.6378;

        factor = yCut + deltaY * (1.0 - std::pow(xxc, p));
    }
    else
    {
        constexpr double yCut = 1.1507;
        constexpr double alpha = 0.8985;
        constexpr double lambda = 0.01651;
        constexpr double n = 0.6620;

        const Scalar shiftedCoordinate = (xxc - 1.0)/lambda;

        if (shiftedCoordinate < 0.0)
            DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::advectionVelocity: invalid shifted high-branch coordinate.");

        const Scalar decay = std::exp(-std::pow(shiftedCoordinate, n));

        factor = yCut * (alpha + (1.0 - alpha)*decay);
    }

    return factor*waterVelocity;
}


template<class Scalar>
Scalar buoyancyVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar g, Scalar drho_, Scalar muL_, Scalar muG_)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::buoyancy: invalid input.");

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius );
    const Scalar x = 0.5*bubbleLength/throatRadius;
    Scalar factor = 0.0;
    Scalar xxc = x / 0.99;

    if (x < 0.99)
    {
        factor = 0.9798 * std::exp(-(2.2296 * xxc) - 2.7798 * xxc * xxc * xxc);
    }
    else
    {
        const Scalar base = 1.0 + 5.9207 * (xxc - 1.0);

        if (base <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::buoyancyVelocity: invalid fitted power-law base.");

        factor = 0.006539 / std::pow(base, 1.4865);
    }
    
    const Scalar stokesVelocity = (2.0/9.0) * (bubbleRadius*bubbleRadius * g * drho_ / muL_);

    return factor*stokesVelocity;
}

} // namespace Dumux::BubbleModel::NoSlip

#endif
