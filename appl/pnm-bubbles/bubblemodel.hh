// bubble-velocity-model.hh
#ifndef DUMUX_PNM_BUBBLE_MODEL_KRS_HH
#define DUMUX_PNM_BUBBLE_MODEL_KRS_HH

#include <cmath>

#include <dune/common/exceptions.hh>

namespace Dumux::BubbleModel {

template<class Scalar>
Scalar advectionVelocity(Scalar x, Scalar uW)
{
    if (x <= 0.0 || x >= 1.0)
        DUNE_THROW(Dune::InvalidStateException,
            "BubbleVelocityModel::advection: invalid x value.");

    const Scalar d = 0.01;
    const Scalar xCrit = (M_PI / 6.0) * std::pow(1.0 - d, 3.0);

    Scalar fp = 0.0;

    if (x <= xCrit)
        fp = 2.081 + 0.0347*x - 3.103*x*x;
    else
        fp = 1.054 + 0.01377 * std::pow(x, -4.14778);

    return x * fp * uW;
}

template<class Scalar>
Scalar buoyancyVelocity(Scalar x, Scalar uHR)
{
    if (x <= 0.0 || x >= 1.0)
        DUNE_THROW(Dune::InvalidStateException,
            "BubbleVelocityModel::buoyancy: invalid x value.");

    const Scalar d = 0.01;
    const Scalar xCrit = (M_PI / 6.0) * std::pow(1.0 - d, 3.0);

    Scalar fg = 0.0;

    if (x <= xCrit)
        fg = -0.2533 + 0.9760 * std::exp(-6.3850*x);
    else
        fg = 5.4882e-5 + 12.2786 * std::exp(-13.2600*x);

    return x * fg * uHR;
}

template<class Scalar>
Scalar length(Scalar rBubble, Scalar throatRadius)
{
    if (rBubble <= 0.0 || throatRadius <= 0.0)
        return 0.0;

    const Scalar rr = rBubble / throatRadius;
    const Scalar factor = 3.131783 - 3.398290*rr + 2.239250*rr*rr;

    return factor * rBubble;
}

} // namespace Dumux::BubbleVelocityModel

#endif