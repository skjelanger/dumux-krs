// bubble-velocity-model.hh
#ifndef DUMUX_PNM_BUBBLE_MODEL_KRS_HH
#define DUMUX_PNM_BUBBLE_MODEL_KRS_HH

#include <cmath><s

#include <dune/common/exceptions.hh>

namespace Dumux::BubbleModel {

template<class Scalar>
Scalar conductanceRatio(Scalar curvatureRadius,
                        Scalar bubbleLength,
                        Scalar throatRadius,
                        Scalar throatLength)
{
    if (curvatureRadius <= 0.0 || bubbleLength <= 0.0 || throatRadius <= 0.0 || throatLength <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::conductanceRatio: invalid input.");

    const Scalar x = 0.5 * bubbleLength / throatRadius;

    if (x <= 0.96)
        return 1.0;

    const Scalar base = 1.0 + 19.01622677 * ((x / 0.90059522) - 1.0);
    const Scalar fc = 0.03955165 + std::pow(base, -0.92475311);
    const Scalar curvatureScale = std::pow(curvatureRadius / (0.5 * bubbleLength), -1.0);
    const Scalar aspectScale = std::pow(throatRadius / throatLength, -1.0 / 3.0);

    return curvatureScale * aspectScale * fc;
}

template<class Scalar>
Scalar advectionVelocity(Scalar x, Scalar uW)
{
    if (x <= 0.0 || x >= 1.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleVelocityModel::advection: invalid x value.");

    const Scalar d = 0.01;
    const Scalar xCrit = (M_PI / 6.0) * std::pow(1.0 - d, 3.0);

    Scalar fp = 0.0;

    if (x <= xCrit)
        fp = 2.08168825 + 0.04184128*x - 3.12400856*x*x;     
    else
        fp = 1.05495262 + 0.0133638 * std::pow(x, -4.18747497);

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
        fg = -0.02594381 + 0.96934704 * std::exp(-6.34845398*x);
    else
        fg = 5.62835853e-05 + 1.22580781e+01 * std::exp(-1.32529473e+01*x);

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
    const Scalar factor = 1.72997102 - 2.9692941*rr + 2.24028309*rr*rr;      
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

    const Scalar factor = 0.4718388 * std::pow(LbRt, -3.48675645) + 0.49909267;
    const Scalar curvatureRadius = factor * throatRadius;

    if (curvatureRadius <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::curvatureRadius - Curvature radius is zero or negative.");

    return curvatureRadius;
}

} // namespace Dumux::BubbleVelocityModel

#endif