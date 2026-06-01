// bubble-velocity-model.hh
#ifndef DUMUX_PNM_BUBBLE_MODEL_KRS_HH
#define DUMUX_PNM_BUBBLE_MODEL_KRS_HH

#include <cmath>

#include <dune/common/exceptions.hh>

namespace Dumux::BubbleModel {

template<class Scalar>
Scalar length(Scalar bubbleRadius, Scalar throatRadius)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::length: invalid input.");

    if (bubbleRadius < throatRadius*0.99)
        return 2*bubbleRadius;

    const Scalar x = bubbleRadius / throatRadius;
    const Scalar factor = 1.72997102 - 2.9692941*x + 2.24028309*x*x;      
    const Scalar bubbleLength = 2 * factor * throatRadius;

    if (bubbleLength <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::length - Bubble length is zero or negative.");

    return bubbleLength;
}

template<class Scalar>
Scalar curvatureRadius(Scalar bubbleRadius, Scalar throatRadius)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::curvatureRadius: invalid input.");

    if (bubbleRadius < throatRadius*0.99)
        return bubbleRadius;

    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius);
    const Scalar LbRt = 0.5 * bubbleLength / throatRadius;

    const Scalar factor = 0.4718388 * std::pow(LbRt, -3.48675645) + 0.49909267;
    const Scalar curvatureRadius = factor * throatRadius;

    if (curvatureRadius <= 0.0)
        DUNE_THROW(Dune::Exception,"BubbleModel::curvatureRadius - Curvature radius is zero or negative.");

    return curvatureRadius;
}

template<class Scalar>
Scalar viscousPressure(Scalar bubbleRadius,
                       Scalar throatRadius,    
                       Scalar bubbleVelocity,
                       Scalar LiquidDynamicViscosity)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0 || LiquidDynamicViscosity <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::viscousPressure: invalid input.");

    if (bubbleVelocity == 0.0)
        return 0.0;

    const Scalar bubbleLength = length(bubbleRadius, throatRadius);
    const Scalar bubbleCurvatureRadius = curvatureRadius(bubbleRadius, throatRadius);
    const Scalar x = 0.5 * bubbleLength / throatRadius;

    Scalar pv = 0.0;

    if (x < 0.99)
        pv = std::exp(-3.32256329 + 11.28931526*x - 9.71273253*x*x + 6.93893575*x*x*x);
    else if (x >= 0.99)
        pv = -137.81638742 + 307.88220629 * x;

    const Scalar scale = 1/(bubbleCurvatureRadius * bubbleCurvatureRadius / (bubbleLength * bubbleVelocity *LiquidDynamicViscosity));

    return pv * scale;
}

template<class Scalar>
Scalar conductanceRatio(Scalar bubbleRadius,
                        Scalar throatRadius,
                        Scalar throatLength)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0 || throatLength <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::conductanceRatio: invalid input.");

    const Scalar bubbleLength = length(bubbleRadius, throatRadius);
    const Scalar bubbleCurvatureRadius = curvatureRadius(bubbleRadius, throatRadius);

    if (bubbleCurvatureRadius <= 0.0 || bubbleLength <= 0.0 )
        DUNE_THROW(Dune::InvalidStateException, "BubbleModel::conductanceRatio: could not calculate bubble length or curvature radius.");

    const Scalar x = 0.5 * bubbleLength / throatRadius;

    if (x <= 0.96)
        return 1.0;

    const Scalar base = 1.0 + 22.87515041 * ((x / 0.91185579) - 1.0);
    const Scalar fc = 0.039465 + std::pow(base, -0.87862069);
    const Scalar curvatureScale = std::pow(bubbleCurvatureRadius / (0.5 * bubbleLength), -1.0);
    const Scalar aspectScale = std::pow(throatRadius / throatLength, -1.0 / 3.0);

    return curvatureScale * aspectScale * fc;
}

template<class Scalar>
Scalar advectionVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar uW)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleVelocityModel::advectionVelocity: invalid input.");

    const Scalar bubbleLength = length(bubbleRadius, throatRadius);
    const Scalar x = 0.5 * bubbleLength / throatRadius;
    Scalar fp = 0.0;

    if (x < 0.99)
        fp = 2.08631044 - 0.80363421 * std::pow((x/0.99), 3.99999995);
    else
        fp = 1.09498103 + 0.16247999 * std::pow(x, -4.31844324);
    return fp * uW;
}

template<class Scalar>
Scalar buoyancyVelocity(Scalar bubbleRadius, Scalar throatRadius, Scalar uHR)
{
    if (bubbleRadius <= 0.0 || throatRadius <= 0.0)
        DUNE_THROW(Dune::InvalidStateException, "BubbleVelocityModel::buoyancyVelocity: invalid input.");

    const Scalar bubbleLength = length(bubbleRadius, throatRadius);
    const Scalar x = 0.5 * bubbleLength / throatRadius;
    Scalar fg = 0.0;

    if (x < 0.99)
        fg = 1.33324993 - 2.47410188 * x + 1.15133038 * x*x;
    else
        fg =  std::pow((1+(77.81412203 *((x/0.81892343)-1) )), -1.51221057);

    return fg * uHR;
}

} // namespace Dumux::BubbleVelocityModel

#endif