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

    if (x <= 0.99)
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

    // Fitted excess-length model parameters.
    // The model returns E/rStar, where rStar = filmFactor*throatRadius.
    constexpr double C1 = 0.9964733;
    constexpr double C2 = 0.10827083;
    constexpr double C3 = 0.052515181;
    constexpr double lInf = 0.21523426;
    constexpr double lambda = 0.14373535;

    // The fit was made with rStar = 0.99*r.
    constexpr double filmFactor = 0.99;
    constexpr double pi = 3.141592653589793238462643383279502884;
    constexpr double eps = 1e-12;

    const Scalar r = throatRadius;
    const Scalar rStar = static_cast<Scalar>(filmFactor)*r;
    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);

    // l_b^* = 0.5*l_b/rStar
    const Scalar x = static_cast<Scalar>(0.5)*bubbleLength/rStar;

    if (!std::isfinite(x) || x <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::conductanceRatio: invalid dimensionless bubble length.");

    const auto clamp01 = [](Scalar value)
    {
        return std::max(Scalar(0.0), std::min(1.0, value));
    };

    // Spherical branch, returned as E/rStar.
    const auto sphericalExcessOverRStar = [&](Scalar xStar)
    {
        const Scalar xGeom = static_cast<Scalar>(filmFactor)*xStar;
        const Scalar oneMinusX = std::max(static_cast<Scalar>(1.0) - xGeom, static_cast<Scalar>(eps));
        return Scalar(C1*pi/3.0) * xGeom*xGeom*xGeom* (static_cast<Scalar>(1.0) + static_cast<Scalar>(C2)*xGeom/oneMinusX)/ static_cast<Scalar>(filmFactor);
    };

    const Scalar sphericalExcessAtTransition = sphericalExcessOverRStar(static_cast<Scalar>(1.0));
    const Scalar kappaC = static_cast<Scalar>(1.0) / (static_cast<Scalar>(1.0) + sphericalExcessAtTransition/static_cast<Scalar>(2.0));

    if (!std::isfinite(kappaC) || kappaC <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::conductanceRatio: invalid kappaC.");

    Scalar excessOverRStar = 0.0;

    if (x <= static_cast<Scalar>(1.0))
    {
        excessOverRStar = sphericalExcessOverRStar(x);
    }
    else
    {
        const Scalar exponent = -std::min(static_cast<Scalar>(50.0), std::max(static_cast<Scalar>(-50.0), (x - static_cast<Scalar>(1.0))/static_cast<Scalar>(lambda)));
        const Scalar capLength = static_cast<Scalar>(lInf) + (static_cast<Scalar>(1.0) - static_cast<Scalar>(lInf)) * std::exp(exponent);
        const Scalar w = clamp01(capLength/std::max(x, static_cast<Scalar>(eps)));
        excessOverRStar = static_cast<Scalar>(2.0)*x* (w/kappaC + (static_cast<Scalar>(1.0) - w)/static_cast<Scalar>(C3) - static_cast<Scalar>(1.0));
    }

    if (!std::isfinite(excessOverRStar) || excessOverRStar < 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::conductanceRatio: invalid excess length.");

    const Scalar aspect = rStar/throatLength;
    const Scalar result = static_cast<Scalar>(1.0)/(static_cast<Scalar>(1.0)+aspect*excessOverRStar);

    if (!std::isfinite(result) || result <= 0.0 || result > 1.0)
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

    if (x <= 0.99)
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

    if (x <= 0.99)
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
