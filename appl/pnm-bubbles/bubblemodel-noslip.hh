// bubblemodel-noslip.hh
#ifndef DUMUX_PNM_BUBBLE_MODEL_NO_SLIP_KRS_HH
#define DUMUX_PNM_BUBBLE_MODEL_NO_SLIP_KRS_HH

#include <cmath>

#include <dune/common/exceptions.hh>

namespace Dumux::BubbleModel::NoSlip {

template<class Scalar>
Scalar phi(Scalar bubbleRadius, Scalar throatRadius)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::phi: invalid input." );

    // Relative bubble length uses r* = 0.99 r_ij.
    constexpr double filmFactor = 0.99;

    // Analytical asymptotic limits.
    constexpr double phi0   = 2.09626;
    constexpr double phiInf = 1.0455;
    constexpr double KG     = 0.5623 / 16.0;

    // Fitted transition parameters.
    constexpr double c4 = 0.461;
    constexpr double cp = 0.534;
    constexpr double p  = 19.37;

    const Scalar rStar = static_cast<Scalar>(filmFactor) * throatRadius;

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);

    // l_b^* = l_b / (2 r_ij^*)
    const Scalar x = bubbleLength / (static_cast<Scalar>(2.0) * rStar);

    if (!std::isfinite(x) || x <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::phi:  invalid dimensionless bubble length.");

    const Scalar span = static_cast<Scalar>(phi0 - phiInf);

    // phi(x) = phi_inf + (phi_0 - phi_inf)
    // exp[-x^2/(24 KG (phi_0-phi_inf)) - c4 x^4 - cp x^p]
    const Scalar exponent =
        x*x
        / (
            static_cast<Scalar>(24.0 * KG)
            * span
        )
        + static_cast<Scalar>(c4) * x*x*x*x
        + static_cast<Scalar>(cp)
          * std::pow(x, static_cast<Scalar>(p));

    const Scalar result =
        static_cast<Scalar>(phiInf)
        + span * std::exp(
            -std::min(
                exponent,
                static_cast<Scalar>(700.0)
            )
        );

    if (!std::isfinite(result) || result < static_cast<Scalar>(phiInf) || result > static_cast<Scalar>(phi0))
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::phi: invalid result.");

    return result;
}

template<class Scalar>
Scalar viscousPressure(Scalar bubbleRadius, Scalar throatRadius, Scalar gravityAlongThroat, Scalar densityDifference)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0 || densityDifference < 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::viscousPressure: invalid input.");

    if (gravityAlongThroat == 0.0 || densityDifference == 0.0)
        return 0.0;

    const Scalar bubbleVolume = static_cast<Scalar>(4.0/3.0) * static_cast<Scalar>(M_PI) * bubbleRadius * bubbleRadius * bubbleRadius;
    const Scalar throatArea = static_cast<Scalar>(4.0) * throatRadius * throatRadius;

    const Scalar coupling = BubbleModel::NoSlip::phi( bubbleRadius, throatRadius );

    return coupling * densityDifference * gravityAlongThroat * bubbleVolume / throatArea;
}

template<class Scalar>
Scalar advectionVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar waterVelocity)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::advectionVelocity: invalid input." );

    return BubbleModel::NoSlip::phi(bubbleRadius, throatRadius ) * waterVelocity;
}


template<class Scalar>
Scalar excessLength(Scalar bubbleRadius, Scalar throatRadius)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW( Dune::InvalidStateException, "BubbleModel::NoSlip::excessLength: invalid input." );

    constexpr double C1     = 0.92888314;
    constexpr double C2     = 0.12439651;
    constexpr double C3     = 0.053180594;
    constexpr double lInf   = 0.0200;
    constexpr double lambda = 0.18526349;

    constexpr double filmFactor = 0.99;
    constexpr double eps = 1e-12;

    const Scalar r = throatRadius;
    const Scalar rStar = static_cast<Scalar>(filmFactor) * r;
    const Scalar throatArea = static_cast<Scalar>(4.0) * r * r;
    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar x = bubbleLength / (static_cast<Scalar>(2.0) * rStar);

    if (!std::isfinite(x) || x <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::excessLength: invalid dimensionless bubble length.");

    const auto clamp01 = [](Scalar value)
    {
        return std::max( static_cast<Scalar>(0.0), std::min(static_cast<Scalar>(1.0), value));
    };

    const auto sphericalExcessLength =
        [&](Scalar rb)
    {
        const Scalar gap = r - rb;

        if (gap <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::excessLength: non-positive spherical gap.");

        const Scalar volume = static_cast<Scalar>(4.0/3.0) * static_cast<Scalar>(M_PI) * rb * rb * rb;

        return static_cast<Scalar>(C1) * volume / throatArea * (static_cast<Scalar>(1.0) + static_cast<Scalar>(C2) * rb / gap);
    };

    // Cap conductance from continuity at x = 1.
    const Scalar sphericalExcessAtTransition = sphericalExcessLength(rStar);
    const Scalar kappaC = static_cast<Scalar>(1.0) / (static_cast<Scalar>(1.0) + sphericalExcessAtTransition / (static_cast<Scalar>(2.0) * rStar) );

    Scalar E = 0.0;

    if (x <= static_cast<Scalar>(1.0))
    {
        E = sphericalExcessLength(bubbleRadius);
    }
    else
    {
        const Scalar exponent = -(x - static_cast<Scalar>(1.0)) / static_cast<Scalar>(lambda);
        const Scalar exponentClamped = std::max(static_cast<Scalar>(-50.0), std::min(static_cast<Scalar>(50.0), exponent));
        const Scalar capLength = static_cast<Scalar>(lInf) + (static_cast<Scalar>(1.0) - static_cast<Scalar>(lInf)) * std::exp(exponentClamped);
        const Scalar w = clamp01(capLength / std::max(x, static_cast<Scalar>(eps)) );
        E = static_cast<Scalar>(2.0) * x * rStar * (w / kappaC + (static_cast<Scalar>(1.0) - w) / static_cast<Scalar>(C3) - static_cast<Scalar>(1.0) );
    }

    if (!std::isfinite(E) || E < 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::excessLength: invalid result.");

    return E;
}

template<class Scalar>
Scalar conductanceRatio(Scalar bubbleRadius, Scalar throatRadius, Scalar throatLength)
{
    if (throatLength <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::NoSlip::conductanceRatio: invalid throat length.");

    const Scalar E = excessLength(bubbleRadius, throatRadius);

    return throatLength / (throatLength + E);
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
