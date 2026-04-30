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
        DUNE_THROW(Dune::InvalidStateException, "BubbleVelocityModel::advection: invalid x value.");

    const Scalar d = 0.01;
    const Scalar xCrit = (M_PI / 6.0) * std::pow(1.0 - d, 3.0);

    Scalar fp = 0.0;

    if (x <= xCrit)
        fp = 2.08129702 + 0.03470364*x - 3.10338531*x*x;
    else
        fp = 1.05397374 + 0.01376867 * std::pow(x, -4.14778095);

    return x * fp * uW;
}

template<class Scalar>
Scalar buoyancyVelocity(Scalar x, Scalar uHR)
{
    if (x <= 0.0 || x >= 1.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleVelocityModel::buoyancy: invalid x value.");

    const Scalar d = 0.01;
    const Scalar xCrit = (M_PI / 6.0) * std::pow(1.0 - d, 3.0);

    Scalar fg = 0.0;

    if (x <= xCrit)
        fg = -0.02532835 + 0.97594298 * std::exp(-6.38492375*x);
    else
        fg =  5.49700863e-05 + 1.22813411e+01 * std::exp(-1.32605757e+01*x);

    return x * fg * uHR;
}

template<class Scalar>
Scalar length(Scalar rBubble, Scalar throatRadius)
{
    if (rBubble <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::length - Invalid bubble or throat radius.");

    if (rBubble <= throatRadius*0.99)
        return rBubble;

    const Scalar rr = rBubble / throatRadius;
    const Scalar factor = 1.737358 - 2.98129545*rr + 2.24492379*rr*rr;
    const Scalar bubbleLength = 2 * factor * throatRadius;

    if (bubbleLength <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::length - Bubble length is zero or negative.");

    return bubbleLength;
}

template<class Scalar>
Scalar curvatureRadius(Scalar rBubble, Scalar throatRadius)
{
    if (rBubble <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::curvatureRadius - Invalid bubble or throat radius.");

    if (rBubble <= throatRadius*0.99)
        return rBubble;

    const Scalar bubbleLength = BubbleModel::length(rBubble, throatRadius);
    const Scalar LbRt = 0.5 * bubbleLength / throatRadius;

    const Scalar factor = 0.49968278 + 0.47155416 * std::pow(LbRt, -3.51585691);
    const Scalar curvatureRadius = factor * throatRadius;

    if (curvatureRadius <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::curvatureRadius - Curvature radius is zero or negative.");

    return curvatureRadius;
}

} // namespace Dumux::BubbleVelocityModel

#endif