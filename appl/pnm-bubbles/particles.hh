// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 *
 * \brief Particle tracker for the bubbles in a porenetwork 
 */
#ifndef DUMUX_TEST_1D3D_MICROVESSEL_PARTICLES_HH_KRS
#define DUMUX_TEST_1D3D_MICROVESSEL_PARTICLES_HH_KRS

#include <algorithm>
#include <random>
#include <limits>

#include <dune/grid/common/capabilities.hh>

#include <dumux/particles/particle.hh>
#include <dumux/particles/simpleparticlecloud.hh>
#include <dumux/io/particles/writer.hh>

#include "bubblemodel.hh"

#include <unordered_set>
#include <unordered_map>

namespace Dumux {

template<class GG1D, class SpatialParams, class Problem>
class ParticleAlgorithm
{
    using Particle = Dumux::Particles::Particle<3>;
    using Cloud = Dumux::Particles::SimpleParticleCloud<Particle>;
    using GlobalPosition = Particle::GlobalPosition;
    using Scalar = double;
    static constexpr std::size_t invalidIndex_ = std::numeric_limits<std::size_t>::max();

    using InvadedCallback = std::function<bool(std::size_t elementIdx)>;
    using PoreGasInfoCallback = std::function<std::tuple<Scalar, Scalar>(std::size_t elementIdx, std::size_t localDofIdx)>;

    using ThroatGeometryCallback = std::function<Scalar(std::size_t)>;
    using ThroatFluxCallback = std::function<Scalar(std::size_t)>;

    // values stored for each particle
    struct ParticleData
    {
        std::size_t elementIdx; // in which element this particle is
        double s;              // 0..1 along throat, in buoyancy direction
        double initialS;           // position at start of a run-step
        std::size_t initialElementIdx;           // element at start of a run-step
        double remainingTime; // at which time the particle lives
        double volume; // volume of the bubble
        double velocity;
        bool detached = false; // whether the bubble has detached from the pore body and is now moving through the throat
    };

    struct BubbleCounters
    {
        std::size_t created = 0;
        std::size_t multipleThroatJumps = 0;
        std::size_t merged = 0;
        std::size_t dissolvedInvaded = 0;
        std::size_t phantomInvasion = 0;
        std::size_t stuck = 0;
        std::size_t dissolvedTooBig = 0;
        std::size_t stuckInlet = 0;
        std::size_t exited = 0;
    };

    struct CloudState
    {
        Cloud cloud;
        std::vector<ParticleData> data;
        BubbleCounters bubbleCounters;
        bool doActivateParticlesAtInlet;
        std::unordered_set<std::size_t> spawnedInletPores;        
        std::mt19937 rndGen;
        Scalar fullDt = 0.0;
    };

    struct CloudCompareResult
    {
        bool sameActiveParticles = true;
        bool sameThroats = true;
        bool sameDetachedState = true;

        Scalar maxGlobalPositionError = 0.0;
        Scalar maxVelocityError = 0.0;
    };

    struct NextThroatChoice
    {
        std::size_t throatIdx;
        Scalar entryS;
        Scalar uAway;
    };

    public:
    ParticleAlgorithm(std::shared_ptr<const GG1D> gg,
                  std::shared_ptr<const SpatialParams> spatialParams,
                  std::shared_ptr<Problem> problem)
    : gridGeometry1D_(std::move(gg))
    , cloud_(std::make_shared<Cloud>())
    , spatialParams_(std::move(spatialParams))
    , problem_(std::move(problem))
    {
        reactionRatio_ = getParam<Scalar>("Component.ReactionRatio"); // [kg liquid / kg gas]
        muL_  = getParam<Scalar>("1.Component.LiquidDynamicViscosity");  // wetting liquid [Pa s]
        muG_  = getParam<Scalar>("2.Component.GasDynamicViscosity");    // gas [Pa s]
        rhoL_ = getParam<Scalar>("1.Component.LiquidDensity");    // wetting liquid [kg/m^3]
        rhoG_ = getParam<Scalar>("2.Component.GasDensity");       // gas [kg/m^3]
        drho_ = rhoL_ - rhoG_;

        oxygenFlux_ = getParam<Scalar>("Problem.OxygenFlux"); // [kg/m²s]
        clSurfaceArea_ = getParam<Scalar>("Problem.ClSurfaceArea"); // [m²]
        

        doActivateParticlesAtInlet_ = getParam<bool>("Particles.ActivateParticlesAtInlet");
        injectionProbability_ = getParam<Scalar>("Particles.InjectionProbability");
        randomSource_ = getParam<bool>("Particles.RandomSource");
        singleInjection_ = getParam<bool>("Particles.SingleInjection");
        fixedBubbleSize_ = getParam<Scalar>("Particles.FixedBubbleSize");

        useBuoyancy_ = getParam<bool>("BubbleVelocityModel.UseBuoyancy");
        useAdvection_ = getParam<bool>("BubbleVelocityModel.UseAdvection");
        fixedBubbleVelocity_ = getParam<Scalar>("BubbleVelocityModel.FixedVelocity");
        
        particleLogging_ = getParam<bool>("Output.ParticleLogging");
        debugParticles_ = getParam<bool>("Output.DebugParticles");

        // calculate detachment radius
        const Scalar contactRadius = getParam<Scalar>("Component.ContactRadius");
        const Scalar fixedDetachmentRadius = getParam<Scalar>("Component.FixedDetachmentRadius", 0.0);
        const Scalar gForce = getParam<Scalar>("Problem.gForce");
        const Scalar surfaceTension = getParam<Scalar>("SpatialParams.SurfaceTension");
        
        if (fixedDetachmentRadius != 0.0)
            detachmentRadius_ = fixedDetachmentRadius;
        else if (gForce > 0.0)
            detachmentRadius_ = std::pow((3*contactRadius*surfaceTension / (2*gForce*9.81*(rhoL_ - rhoG_))), 1.0/3.0);
        else
            DUNE_THROW(Dune::Exception, "Invalid detachment radius: either gForce must be > 0 or a fixedDetachmentRadius must be provided.");
        detachmentVolume_ = sphericalVolume_(detachmentRadius_);

        // Handy printouts
        std::cout << "Detachment radius: " << detachmentRadius_ << ".\n";
        std::cout << "Single injection: " << std::boolalpha << singleInjection_ << ".\n";
        std::cout << "Random source: " << std::boolalpha << randomSource_ << ".\n";

        initializeData_();
        cacheGeometryRadii_();
    }
    // run is more of a "step" where we iterate one dt.
    void run(const double dt, const double fullDt)
    {
        data_.resize(cloud_->size(false));
        fullDt_ = fullDt; //TODO: CAN THIS BE REMOVED?
        currentInvadedThroatBubbleIds_.clear();

        // save intial position 
        cloud_->forEachActiveParticle([&](auto& p){
            auto& pd = data_[p.id()];
            pd.initialS = pd.s;
            pd.initialElementIdx = pd.elementIdx;
            pd.remainingTime = dt;
        });

        // activate new particles at the inlet
        if (doActivateParticlesAtInlet_)
        {
            if (debugParticles_)
                std::cout << "\n INJECTING GAS";
            activateParticlesAtInlet(dt);
        }

        // move the particles with the given velocity field through the grid
        if (debugParticles_)
            std::cout << "\n MOVING BUBBLES \n";
        cloud_->forEachActiveParticle([&](auto& p){
            moveParticle_(p);
        });

        mergeCloseBubbles_();
        constructBubbleThroatState_();

        previousInvadedThroatBubbleIds_.swap(currentInvadedThroatBubbleIds_);
    }

    void setInvadedCallback(InvadedCallback f) { isInvaded_ = std::move(f); }
    void setGetPoreGasInfoCallback(PoreGasInfoCallback cb) { getPoreGasInfo_ = std::move(cb); }
    void setThroatLengthCallback(ThroatGeometryCallback cb) { throatLength_ = std::move(cb); }
    void setPoreToPoreDistanceCallback(ThroatGeometryCallback cb) { poreToPoreDistance_ = std::move(cb); }
    void setWettingThroatFluxCallback(ThroatFluxCallback cb) { getWettingThroatFlux_ = std::move(cb); }

    std::shared_ptr<Cloud> cloud() { return cloud_; }
    std::shared_ptr<const Cloud> cloud() const { return cloud_; }
    const std::vector<ParticleData>& data() const { return data_; }

    // function for calculating the inlet source density by calculating the volume of all the inlet pores.
    void updateInletSourceDistribution()
    {
        if (!getPoreGasInfo_)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: getPoreGasInfo_ callback not set");

        const Scalar mDotTot = oxygenFlux_ * clSurfaceArea_;
        int nInletSCVs = 0;
        Scalar Vsum = 0.0;

        for (auto throatIdx : problem_->inletThroats())
        {
            const auto localDofIdx = problem_->localDofIdxS0(throatIdx);

            Scalar sn=0.0, Vp=0.0;
            std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdx);
            Vsum += Vp;
            ++nInletSCVs;
        }

        sourceDensity_ = (Vsum > 0.0) ? (mDotTot / Vsum) : 0.0;

        std::cout << "\n ====== PNM source terms =====\nBubble inlet scvs: " << nInletSCVs
                << ", Vsum=" << Vsum << " [m^3]"
                << ", total source=" << mDotTot << " [kg/s]"
                << ", sourceDensity=" << sourceDensity_ << " [kg/m^3s]\n\n";
    }

    const BubbleCounters& bubbleCounters() const { return bubbleCounters_; }

    std::vector<std::size_t> bubbleCountInPoreBodies(std::size_t numDofs) const // function used for logging
    {
        std::vector<std::size_t> counts(numDofs, 0);

        cloud_->forEachActiveParticle([&](const auto& p)
        {
            const auto& pd = data_[p.id()];
            const auto throatIdx = pd.elementIdx;

            std::size_t poreDofIdx;
            if (pd.s < 0.5)
                poreDofIdx = problem_->poreDofIdxS0(throatIdx);
            else
                poreDofIdx = problem_->poreDofIdxS1(throatIdx);

            if (poreDofIdx < counts.size())
                counts[poreDofIdx]++;
        });

        return counts;
    }

    struct BubblePoreEvent
    {
        enum class Type
        {
            ChangedThroat,
            ChangedPore,
            Created,
            Growth,
            Detached,
            Dissolved,
            Exited,
            Merged,
            Moving
        };

        Type type;

        std::size_t bubbleId;
        double volume;
        double dt;
        double remainingTime = 0.0;
        std::size_t fromPore;
        std::size_t toPore;
        std::size_t fromThroat;
        std::size_t toThroat;
        double velocity = 0.0;
    };

    using BubblePoreEventCallback = std::function<void(const BubblePoreEvent&)>;
    void setBubblePoreEventCallback(BubblePoreEventCallback cb) { bubblePoreEventCallback_ = std::move(cb); }

    void resetPhantomInvasionTracking()
    {
        previousInvadedThroatBubbleIds_.clear();
        currentInvadedThroatBubbleIds_.clear();
    }

    Scalar bubbleRadius(const ParticleData& pd) const { return sphericalRadius_(pd.volume); } // used by bubble-logger.hh

    CloudState getCloud() const
    {
        return CloudState{
            *cloud_,
            data_,
            bubbleCounters_,
            doActivateParticlesAtInlet_,
            spawnedInletPores_,
            rndGen_,
            fullDt_
        };
    }

    void restoreCloud(const CloudState& state)
    {
        if (debugParticles_)
            std::cout << "Restoring particle cloud.\n";
        *cloud_ = state.cloud;
        data_ = state.data;
        bubbleCounters_ = state.bubbleCounters;
        doActivateParticlesAtInlet_ = state.doActivateParticlesAtInlet;
        spawnedInletPores_ = state.spawnedInletPores;
        rndGen_ = state.rndGen;
        fullDt_ = state.fullDt;

        constructBubbleThroatState_();
    }

    CloudCompareResult compareClouds(const CloudState& a, const CloudState& b) const
    {
        CloudCompareResult result;

        if (a.cloud.size(true) != b.cloud.size(true))
        {
            result.sameActiveParticles = false;
            result.maxGlobalPositionError = std::numeric_limits<Scalar>::max();
            result.maxVelocityError = std::numeric_limits<Scalar>::max();
            return result;
        }

        std::vector<bool> activeA(a.data.size(), false);
        std::vector<bool> activeB(b.data.size(), false);

        particles(a.cloud).begin(); // ensure ADL is visible

        for (const auto& p : particles(a.cloud))
            activeA[p.id()] = true;

        for (const auto& p : particles(b.cloud))
            activeB[p.id()] = true;

        for (std::size_t id = 0; id < activeA.size(); ++id)
        {
            if (activeA[id] != activeB[id])
            {
                result.sameActiveParticles = false;
                result.maxGlobalPositionError = std::numeric_limits<Scalar>::max();
                result.maxVelocityError = std::numeric_limits<Scalar>::max();
                return result;
            }

            if (!activeA[id])
                continue;

            const auto& pdA = a.data[id];
            const auto& pdB = b.data[id];

            if (pdA.elementIdx != pdB.elementIdx)
                result.sameThroats = false;

            if (pdA.detached != pdB.detached)
                result.sameDetachedState = false;

            const auto globalPosition = [&](const ParticleData& pd)
            {
                const auto throatIdx = pd.elementIdx;
                GlobalPosition x = problem_->throatX0(throatIdx);
                x.axpy(pd.s * poreToPoreDistance_(throatIdx), problem_->throatDirUp(throatIdx));
                return x;
            };

            const auto xA = globalPosition(pdA);
            const auto xB = globalPosition(pdB);

            Scalar globalDist2 = 0.0;
            for (int dim = 0; dim < 3; ++dim)
                globalDist2 += (xA[dim] - xB[dim])*(xA[dim] - xB[dim]);

            const Scalar globalDist = std::sqrt(globalDist2);

            result.maxGlobalPositionError = std::max(result.maxGlobalPositionError, globalDist);
            result.maxVelocityError = std::max(result.maxVelocityError, std::abs(pdA.velocity - pdB.velocity));
        }

        return result;
    }

private:
    // spawn particles at the inlet during the current dt step
    void activateParticlesAtInlet(const Scalar dt)
    {
        if (problem_->inletThroats().empty())        
            throw std::runtime_error("NO INLET THROATS FOUND!");

        if (cloud_->size(true) >= cloud_->size(false))
            throw std::runtime_error("PARTICLE POOL IS FULLL!");

        if (!randomSource_)
        {
            for (const auto throatIdx : problem_->inletThroats())
            {
                const auto localDofIdx = problem_->localDofIdxS0(throatIdx);

                Scalar sn = 0.0, Vp = 0.0, growthTime = dt;
                std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdx);
                const Scalar poreRadius = poreRadius_(throatIdx, localDofIdx);
                const Scalar r_t = throatRadius_(throatIdx);
                const Scalar L_t = poreToPoreDistance_(throatIdx);

                // loop until growth time is over (this allows a bubble to detach and then a new to form in the same timestep)
                while (growthTime > 0.0)
                {
                    // calculate the bubble radius based on the available gas in the pore.
                    Scalar gasSourceMass = growthTime * sourceDensity_ * Vp; // kg 
                    Scalar sourceVolume = gasSourceMass / rhoG_; // m^3
                    Scalar waterSinkMass = gasSourceMass * reactionRatio_; // kg

                    const auto poreDofIdx = poreDofIdx_(throatIdx, localDofIdx);
                    const bool inletThroatInvaded = isInvaded_(throatIdx);
                    const bool inletPoreInvaded = poreHasInvadedThroat_(poreDofIdx);

                    // If the inlet throat is invaded, or the inlet pore is connected to any invaded throat,
                    // add the newly produced gas directly to the continuum gas phase.
                    if (inletThroatInvaded || inletPoreInvaded || detachmentRadius_ >= poreRadius)
                    {
                        if (debugParticles_)
                            std::cout << "[Pore " << poreDofIdx << "] "
                                << "throatInvaded=" << std::boolalpha << inletThroatInvaded
                                << ", poreInvaded=" << inletPoreInvaded
                                << ", detachment radius bigger than pore="
                                << (detachmentRadius_ >= poreRadius)
                                << ". Dissolving source directly.\n";

                        problem_->addGasMass(throatIdx, localDofIdx, gasSourceMass);
                        problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                        problem_->gasStats().continuumGasMassAdded += gasSourceMass;

                        // dissolve bubbles in the invaded throat or invaded source pore.
                        if (inletThroatInvaded)
                            dissolveBubblesInThroat_(throatIdx);
                        else if (inletPoreInvaded)
                            dissolveBubblesInPore_(poreDofIdx);

                        break;
                    }

                    // Fallback: if the local saturation reports gas, also put source into continuum.
                    if (sn > 0.0)
                    {
                        if (debugParticles_)
                            std::cout << "[Pore " << poreDofIdx << "] " << "has non-wetting phase saturation " << sn << ", dissolving source directly and removing pore-body bubbles.\n";

                        problem_->addGasMass(throatIdx, localDofIdx, gasSourceMass);
                        problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                        problem_->gasStats().continuumGasMassAdded += gasSourceMass;

                        dissolveBubblesInPore_(poreDofIdx);

                        break;
                    }

                    // Look for existing bubbles within the pore-body
                    Particle* existingParticle = nullptr;
                    std::optional<std::size_t> existingBubbleId;
                    
                    int found = 0;
                    cloud_->forEachActiveParticle([&](auto& particle){
                        const auto id = particle.id();
                        auto& pd = data_[id];
                        if (pd.elementIdx != throatIdx) return;
                        if (pd.detached) return; // if the bubble is detached it cannot grow
                        if (!bubbleIsInPoreBody_(throatIdx, localDofIdx, pd, poreRadius)) return;
                        ++found;
                        if (found == 1) { existingParticle = &particle; existingBubbleId = id; }
                    });

                    if (found > 1)
                        throw std::runtime_error("More than one non-detached bubble found within pore-body boundaries!");

                    // Bubble already exist, add the gas directly to the existing bubble.
                    if (existingParticle && existingBubbleId)
                    {
                        auto& pd = data_[*existingBubbleId];
                        const auto totalGasVolume = sourceVolume + pd.volume;

                        if (totalGasVolume < detachmentVolume_)
                        {
                            pd.volume = totalGasVolume;
                            pd.remainingTime = 0.0;
                            growthTime = 0.0;
                            if (debugParticles_)
                                std::cout << "[Throat " << throatIdx << "] " << "Updating bubble " << *existingBubbleId << " with new mass, new radius: " << sphericalRadius_(pd.volume) << "\n";              
                        }
                        else
                        {
                            const Scalar sourceVolumeRate = sourceVolume / growthTime;
                            const Scalar neededVolume = std::max(Scalar(0.0), detachmentVolume_ - pd.volume);
                            const Scalar tGrow = neededVolume / sourceVolumeRate;
                            pd.volume = detachmentVolume_;
                            pd.remainingTime -= tGrow;
                            sourceVolume = neededVolume;
                            gasSourceMass = sourceVolume * rhoG_;
                            waterSinkMass = gasSourceMass * reactionRatio_;

                            if (debugParticles_)
                                std::cout << "[Throat " << throatIdx << "] " << "Bubble " << *existingBubbleId << " grew and detached, new radius:" << sphericalRadius_(pd.volume) << ".\n"; 
                            pd.remainingTime = growthTime - tGrow;
                            pd.detached = true;
                            pd.velocity = 0.0; //bubbleVelocityModel_(throatIdx, pd.volume); Don't think this value matters at this point
                            growthTime -= tGrow;

                            emitBubblePoreEvent_(
                                BubblePoreEvent::Type::Detached,
                                *existingParticle,
                                pd,
                                poreDofIdx,
                                poreDofIdx,
                                throatIdx,
                                throatIdx
                            );
                        }

                        const Scalar bubbleRadius = sphericalRadius_(pd.volume);
                        const Scalar bubbleLength = BubbleModel::length(sphericalRadius_(pd.volume), r_t);
                        
                        problem_->addBubbleVolume(throatIdx, localDofIdx, sourceVolume); // adding source volume as bubble volume
                        problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                        problem_->gasStats().bubbleGasMassAdded += gasSourceMass;
                        problem_->addBubbleInjectedGasMass(throatIdx, localDofIdx, gasSourceMass);

                        emitBubblePoreEvent_(
                            BubblePoreEvent::Type::Growth,
                            *existingParticle,
                            pd,
                            poreDofIdx_(throatIdx, localDofIdx),
                            poreDofIdx_(throatIdx, localDofIdx),
                            throatIdx,
                            invalidIndex_
                        );

                        if (bubbleRadius >= poreRadius || bubbleLength >= L_t)
                        {
                            if (debugParticles_)
                                std::cout << "[Throat " << throatIdx << "] " << "New gas supplied to bubble made it too big, dissolving gas.\n";

                            // dissolve the pre-existing bubble
                            const Scalar bubbleMass = (pd.volume * rhoG_);
                            problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume); // removing volume occupied by pre-existing bubble. The new sourceVolume is not in bubble form so we can ignore that.
                            problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;
                            bubbleCounters_.dissolvedTooBig++;

                            emitBubblePoreEvent_(
                                BubblePoreEvent::Type::Dissolved,
                                *existingParticle,
                                pd,
                                poreDofIdx_(throatIdx, localDofIdx),
                                poreDofIdx_(throatIdx, localDofIdx),
                                throatIdx,
                                invalidIndex_
                            );

                            cloud_->deactivateParticle(*existingParticle);
                            pd.remainingTime = 0.0;
                            break;
                        }

                        updateGlobalBubblePosition_(*existingParticle, pd);

                        if (pd.detached && growthTime > 0.0)
                            continue;
                        else
                            break;
                    }

                    // Now we can atually add a new bubble, add guard for single injection case.
                    const auto inletPore = poreDofIdx_(throatIdx, localDofIdx);
                    if (singleInjection_ && spawnedInletPores_.count(inletPore))
                        break;

                    // we can actually nucleate a new bubble, 
                    auto& particle = cloud_->spawnParticle();
                    auto& pd = data_[particle.id()];
                    pd.elementIdx = throatIdx;
                    pd.s = 0.0;
                    pd.velocity = 0.0;
                    Scalar bubbleRadius = sphericalRadius_(sourceVolume);

                    if (sourceVolume < detachmentVolume_)
                    {
                        pd.volume = sourceVolume;
                        pd.remainingTime = 0.0;
                        pd.detached = false;
                        growthTime = 0.0;
                        if (debugParticles_)
                            std::cout << "[Throat " << throatIdx << "] " << "New bubble spawned with radius: " << bubbleRadius << "\n";
                    }
                    else
                    {
                        const Scalar sourceVolumeRate = sourceVolume / growthTime;
                        const Scalar tGrow = detachmentVolume_ / sourceVolumeRate;
                        sourceVolume = detachmentVolume_;
                        gasSourceMass = sourceVolume * rhoG_;
                        waterSinkMass = gasSourceMass * reactionRatio_;

                        pd.volume = detachmentVolume_;
                        bubbleRadius = sphericalRadius_(detachmentVolume_);

                        if (debugParticles_)
                            std::cout << "[Throat " << throatIdx << "] " << "Spawned bubble detached with radius: " << bubbleRadius << ".\n";
                        pd.remainingTime = growthTime - tGrow;
                        pd.detached = true;
                        pd.velocity = 0.0; //bubbleVelocityModel_(throatIdx, pd.volume);
                        growthTime -= tGrow;

                        emitBubblePoreEvent_(
                            BubblePoreEvent::Type::Detached,
                            particle,
                            pd,
                            poreDofIdx,
                            poreDofIdx,
                            throatIdx,
                            throatIdx
                        );
                    }

                    const Scalar bubbleLength = BubbleModel::length(bubbleRadius, r_t);

                    updateGlobalBubblePosition_(particle, pd);
                    problem_->addBubbleVolume(throatIdx, localDofIdx, sourceVolume);
                    problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                    problem_->gasStats().bubbleGasMassAdded += gasSourceMass;
                    problem_->addBubbleInjectedGasMass(throatIdx, localDofIdx, gasSourceMass);

                    emitBubblePoreEvent_(
                        BubblePoreEvent::Type::Created,
                        particle,
                        pd,
                        poreDofIdx_(throatIdx, localDofIdx),
                        invalidIndex_,
                        throatIdx,
                        invalidIndex_
                    );

                    bubbleCounters_.created++;

                    // if newly created bubble is too big, dissolve it immediately and add the gas directly to the pore.
                    if (bubbleRadius >= poreRadius || bubbleLength >= L_t)
                    {
                        if (debugParticles_)
                            std::cout << "[Throat " << throatIdx << "] " << "Newly added bubble is already too large, dissolving immediately... \n";

                        // dissolve the pre-existing bubble
                        const Scalar bubbleMass = (pd.volume * rhoG_);
                        problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume); // removing volume occupied by pre-existing bubble. The new sourceVolume is not in bubble form so we can ignore that.
                        problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;
                        bubbleCounters_.dissolvedTooBig++;

                        emitBubblePoreEvent_(
                            BubblePoreEvent::Type::Dissolved,
                            particle,
                            pd,
                            poreDofIdx_(throatIdx, localDofIdx),
                            poreDofIdx_(throatIdx, localDofIdx),
                            throatIdx,
                            invalidIndex_
                        );

                        cloud_->deactivateParticle(particle);
                        pd.remainingTime = 0.0;
                    }

                    if (singleInjection_)
                    {
                        spawnedInletPores_.insert(inletPore);
                        break;
                    }
                } // while (growthTime > 0.0)
            } // for inlet throats
        } // if (!randomSource_)
        else if (randomSource_)
        {
            if (singleInjection_) { doActivateParticlesAtInlet_ = false; }

            // this branch is much less restrictive when adding bubbles then the "normal" injection.
            // random distribution for spawning a particle.
            std::bernoulli_distribution spawn(injectionProbability_);
            std::uniform_real_distribution<Scalar> bubbleRadiusDist(20e-6, 50e-6);

            for (const auto throatIdx : problem_->inletThroats())
            {
                if (!spawn(rndGen_)) continue;
                if (isInvaded_(throatIdx)) continue;

                const auto localDofIdx = problem_->localDofIdxS0(throatIdx);
                Scalar sn = 0.0, Vp = 0.0;
                std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdx);
                const Scalar poreRadius = poreRadius_(throatIdx, localDofIdx);
                // Find existing bubbles within the pore-body                
                int found = 0;
                cloud_->forEachActiveParticle([&](auto& particle){
                    const auto id = particle.id();
                    auto& pd = data_[id];
                    if (pd.elementIdx != throatIdx) return;
                    if (!bubbleIsInPoreBody_(throatIdx, localDofIdx, pd, poreRadius)) return;
                    ++found;
                });

                if (found != 0) continue;

                auto& particle = cloud_->spawnParticle();

                data_.resize(cloud_->size(false));
                auto& pd = data_[particle.id()];
                pd.elementIdx = throatIdx;
                pd.s = 0.0;
                pd.velocity = 0.0;
                pd.remainingTime = dt;
                double bubbleRadius = fixedBubbleSize_;
                if (bubbleRadius == 0.0)
                    bubbleRadius = bubbleRadiusDist(rndGen_);
                pd.volume = sphericalVolume_(bubbleRadius);
                if (pd.volume >= detachmentVolume_)
                {
                    pd.detached = true;
                    emitBubblePoreEvent_(
                        BubblePoreEvent::Type::Detached,
                        particle,
                        pd,
                        poreDofIdx_(throatIdx, localDofIdx),
                        poreDofIdx_(throatIdx, localDofIdx),
                        throatIdx,
                        throatIdx
                    );
                }
                problem_->addBubbleVolume(throatIdx, localDofIdx, pd.volume);

                const Scalar bubbleMass = pd.volume * rhoG_;
                problem_->gasStats().bubbleGasMassAdded += bubbleMass;
                problem_->addBubbleInjectedGasMass(throatIdx, localDofIdx, bubbleMass);
                if (debugParticles_)
                    std::cout << "Added [RANDOM] bubble with radius: " << sphericalRadius_(pd.volume) << " in throat: " << throatIdx << ".\n";

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Created,
                    particle,
                    pd,
                    poreDofIdx_(throatIdx, localDofIdx),
                    invalidIndex_,
                    throatIdx,
                    invalidIndex_
                );

                updateGlobalBubblePosition_(particle, pd);
                bubbleCounters_.created++;            
            }
        }
    }

    void moveParticle_(Particle& particle)
    {
        auto& pd = data_[particle.id()];
        Scalar iteration = 0;            
        Scalar bubbleRadius = sphericalRadius_(pd.volume);

        while (pd.remainingTime > 0.0 && pd.detached)
        {
            iteration += 1;
            if (iteration > 2)
            {
                if (debugParticles_)
                    std::cout << "Moving bubbles iteration: " << iteration << ".\n";
            }
            if (iteration == 3)
                bubbleCounters_.multipleThroatJumps++;            
            const auto throatIdx = pd.elementIdx;

            // If the bubble is already in an invaded throat, dissolve it immediately. TODO: can probably be removed if dissolving bubbles when invasion happens.
            auto localDofIdx = (pd.s < 0.5) ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);
            if (isInvaded_(throatIdx) || (poreRadius_(throatIdx, localDofIdx) <= bubbleRadius))
            {
                const auto poreDofIdx = poreDofIdx_(throatIdx, localDofIdx);
                const Scalar bubbleMass = pd.volume * rhoG_;

                problem_->addGasMass(throatIdx, localDofIdx, bubbleMass);
                problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume);
                problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;

                if ((poreRadius_(throatIdx, localDofIdx) <= bubbleRadius))
                {
                    if (debugParticles_)
                        std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id() << " is too large, dissolving it in scv " << localDofIdx << ".\n";
                    bubbleCounters_.dissolvedTooBig++;
                }
                else if(isInvaded_(throatIdx))
                {
                    if (debugParticles_)
                        std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id() << " invaded, dissolving it in scv " << localDofIdx << ".\n";
                    bubbleCounters_.dissolvedInvaded++;

                    // Track the bubble IDs that are still active in this invaded throat.
                    // A phantom invasion is then counted when the same bubble ID shows up again
                    // in the next fixed-point iteration for the same invaded throat.
                    const bool wasSeenInPreviousIteration = previousInvadedThroatBubbleIds_.find(particle.id()) != previousInvadedThroatBubbleIds_.end();
                    if (wasSeenInPreviousIteration)
                        bubbleCounters_.phantomInvasion++;

                    currentInvadedThroatBubbleIds_.insert(particle.id());
                }

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Dissolved,
                    particle,
                    pd,
                    poreDofIdx,
                    poreDofIdx,
                    throatIdx,
                    invalidIndex_
                );

                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                return;
            }

            const Scalar L = poreToPoreDistance_(throatIdx);

            // Calculate bubble velocity in the current throat.
            pd.velocity = bubbleVelocityModel_(throatIdx, pd.volume);
            
            const Scalar dsdt = pd.velocity / L; // how much s advances per time

            emitBubblePoreEvent_(
                BubblePoreEvent::Type::Moving,
                particle,
                pd,
                invalidIndex_,
                invalidIndex_,
                throatIdx,
                invalidIndex_
            );

            // try to advance within remaining time
            const Scalar sInitial = pd.s;
            const Scalar ds = dsdt * pd.remainingTime; //how far the bubble can move in this step
            const Scalar sNew = sInitial + ds; // new bubble position in throat

            // If the bubble has moved from one half of the throat to the next, we need to move the bubble Volume from S0 to S1
            if (sInitial < 0.5 && sNew >= 0.5)
            {
                problem_->moveBubbleVolume(throatIdx, problem_->localDofIdxS0(throatIdx), problem_->localDofIdxS1(throatIdx), pd.volume);
                if (debugParticles_)
                    std::cout << "Moving bubble " << particle.id() << " to new scv (S1) in throat "<< throatIdx << ". Volume: " << pd.volume << ".\n";

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::ChangedPore,
                    particle,
                    pd,
                    poreDofIdx_(throatIdx, problem_->localDofIdxS0(throatIdx)),
                    poreDofIdx_(throatIdx, problem_->localDofIdxS1(throatIdx)),
                    throatIdx,
                    throatIdx
                );
                
            } else if (sInitial >= 0.5 && sNew < 0.5)
            {
                problem_->moveBubbleVolume(throatIdx, problem_->localDofIdxS1(throatIdx), problem_->localDofIdxS0(throatIdx), pd.volume);
                if (debugParticles_)
                    std::cout << "Moving bubble " << particle.id() << " to new scv (S0) in throat "<< throatIdx << ". Volume: " << pd.volume << ".\n";
                
                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::ChangedPore,
                    particle,
                    pd,
                    poreDofIdx_(throatIdx, problem_->localDofIdxS1(throatIdx)),
                    poreDofIdx_(throatIdx, problem_->localDofIdxS0(throatIdx)),
                    throatIdx,
                    throatIdx
                );
            }

            // bubble is done moving when sNew < 1.0 and sNew > 0.0, because it then is stopping in the same throat it started.
            if (sNew < 1.0 && sNew > 0.0)
            {
                pd.s = sNew;
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                if (debugParticles_)
                    std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id() << " moved to s position "<< sNew << ".\n";
                return;
            }

            // We have reached the end of the throat. bubblevolume has already been moved correctly.
            //calculate the distance moved in this throat (dsToEnd) and the time it took to move there (tToEnd), so that we can update the remaining time correctly.
            Scalar dsToEnd;
            if (sNew >= 1.0)
                dsToEnd = (1.0 - pd.s);
            else if (sNew <= 0.0)
                dsToEnd = (0.0 - pd.s);
            else
                throw std::runtime_error("Cannot compute tToEnd unless bubble reached throat end.");
            const Scalar tToEnd = dsToEnd / dsdt;
            pd.remainingTime -= tToEnd;

            // updating the bubble position in existing pore-throat, in case it becomes stuck.
            if (sNew >= 1.0) 
                pd.s = 1.0;
            else if (sNew <= 0.0)
                pd.s = 0.0;
            else
                throw std::runtime_error("Something strange happened with ending position of bubble.");

            // check if this is an outlet.
            localDofIdx = (sNew >= 1.0) ? problem_->localDofIdxS1(throatIdx) : problem_->localDofIdxS0(throatIdx); // this has to be S1, since we now are at the end of the throat.
            const auto poreDofIdx = poreDofIdx_(throatIdx, localDofIdx); // this has to be S1, since we now are at the end of the throat.

            const bool leavesThroughS0 = sNew <= 0.0;
            const bool leavesThroughS1 = sNew >= 1.0;

            if (problem_->isOutletThroat(throatIdx) && leavesThroughS1)
            {
                const Scalar bubbleMass = pd.volume * rhoG_;

                if (debugParticles_)
                    std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id() << " exited domain at outlet.\n";
                problem_->gasStats().bubbleGasExitedTopMass += bubbleMass;
                bubbleCounters_.exited++;

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Exited,
                    particle,
                    pd,
                    poreDofIdx,
                    invalidIndex_,
                    throatIdx,
                    invalidIndex_
                );

                problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume);
                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            if (problem_->isInletThroat(throatIdx) && leavesThroughS0)
            {
                if (debugParticles_)
                    std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id() << " reached inlet again.\n";
                pd.s = 0.0;
                // pd.velocity = 0.0;
                // TODO: mark as detached here?
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                bubbleCounters_.stuckInlet++;
                return;
            }

            // Bubble has reached the end of the throat. Find next throat and move the bubble.
            bool dissolveCurrentBubble = false;
            const auto next = pickNextThroat_(throatIdx, localDofIdx, poreDofIdx, pd.volume, dissolveCurrentBubble);
            if (!next && dissolveCurrentBubble)
            {
                if (debugParticles_)
                    std::cout << "[Throat " << throatIdx << "] " << "Found no next throat, dissolved bubble " << particle.id() << " in " << localDofIdx <<".\n";
                const Scalar bubbleMass = pd.volume * rhoG_;

                problem_->addGasMass(throatIdx, localDofIdx, bubbleMass);
                problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume);
                problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Dissolved,
                    particle,
                    pd,
                    poreDofIdx,
                    poreDofIdx,
                    throatIdx,
                    invalidIndex_
                );

                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                return;
            }

            if (!next && !dissolveCurrentBubble)
            {
                if (debugParticles_)
                {
                    std::cout << "[Throat " << throatIdx << "] "
                        << "Found no next throat - bubble " << particle.id()
                        << " is stuck in localDofIdx " << localDofIdx
                        << ", pore " << poreDofIdx
                        << ", s=" << pd.s << ".\n";
                }
                updateGlobalBubblePosition_(particle, pd);
                pd.remainingTime = 0.0;
                pd.velocity = 0.0; // need to set velocity to 0, since it should not make a viscous pressure anymore.
                // TODO: mark as detached here?
                return;
            }

            // Moving bubble to next throat and start at s=0 (bubble volume was already moved)
            const auto nextThroatIdx = next->throatIdx;
            const auto entryS = next->entryS;
            const auto uAway = next->uAway;

            if (debugParticles_)
            {
                std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id()
                    << " moved to throat " << nextThroatIdx
                    << ", entryS=" << entryS
                    << ", uAway=" << uAway << ".\n";
            }

            emitBubblePoreEvent_(
                BubblePoreEvent::Type::ChangedThroat,
                particle,
                pd,
                poreDofIdx,
                poreDofIdx,
                throatIdx,
                nextThroatIdx
            );

            pd.elementIdx = nextThroatIdx;
            pd.s = entryS;
            updateGlobalBubblePosition_(particle, pd);

            // loop continues with leftover remainingTime in the while loop
        }
    }

    std::optional<NextThroatChoice>
    pickNextThroat_(std::size_t fromThroatIdx, std::size_t localDofIdx, std::size_t poreDofIdx, Scalar bubbleVolume, bool& dissolveCurrentBubble)
    {
        const auto& ranked = problem_->rankedThroatsOfPore(poreDofIdx);

        if (ranked.empty())
            throw std::runtime_error("NO RANKED THROATS FOUND!");

        // 1) dissolve if the pore is too small to accomodate the bubble without deformation
        if (sphericalRadius_(bubbleVolume) >= poreRadius_(fromThroatIdx, localDofIdx)) {
            if (debugParticles_)
                std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << " is too small for bubble radius " << sphericalRadius_(bubbleVolume) << ".\n";
            bubbleCounters_.dissolvedTooBig++;
            dissolveCurrentBubble = true;
            return std::nullopt;
        }

        // Find best throat
        std::optional<NextThroatChoice> bestThroat;
        bool bestTooSmall = false;   
        for (std::size_t i = 0; i < ranked.size(); ++i)
        {
            const auto tidx = static_cast<std::size_t>(ranked[i]);

            const Scalar r_t = throatRadius_(tidx);
            const Scalar L_t = poreToPoreDistance_(tidx);
            const Scalar bubbleLength = BubbleModel::length(sphericalRadius_(bubbleVolume), r_t);

            // signed velocity along the throat's S0 -> S1 direction
            const Scalar u = bubbleVelocityModel_(tidx, bubbleVolume);

            Scalar entryS;
            Scalar uAway;

            if (problem_->poreDofIdxS0(tidx) == poreDofIdx)
            {
                entryS = 0.0;
                uAway = u;
            }
            else if (problem_->poreDofIdxS1(tidx) == poreDofIdx)
            {
                entryS = 1.0;
                uAway = -u;
            }
            else
                throw std::runtime_error("Candidate throat is not connected to current pore.");

            if (uAway <= 0.0)
                continue;

            if (!bestThroat || uAway > bestThroat->uAway)
            {
                bestThroat = NextThroatChoice{tidx, entryS, uAway};
                bestTooSmall = bubbleLength >= L_t;
            }
        }

        // 2) Dissolve if best throat is too small.
        if (bestThroat && bestTooSmall)
        {
            const auto bestThroatIdx = bestThroat->throatIdx;
            const Scalar bubbleRadius = sphericalRadius_(bubbleVolume);
            const Scalar bestThroatRadius = throatRadius_(bestThroatIdx);
            const Scalar bestThroatLength = poreToPoreDistance_(bestThroatIdx);
            const Scalar bestBubbleLength = BubbleModel::length(bubbleRadius, bestThroatRadius);

            bubbleCounters_.dissolvedTooBig++;

            if (debugParticles_)
            {
                std::cout << "[Throat " << fromThroatIdx << "] "
                    << "bubble is too big for best throat " << bestThroatIdx
                    << ". Bubble radius: " << bubbleRadius << ", throat radius: " << bestThroatRadius
                    << ", bubble length: " << bestBubbleLength << ", throat length: " << bestThroatLength << ".\n";
            }

            dissolveCurrentBubble = true;
            return std::nullopt;
        }

        // 3) dissolve if there is already a non-wetting phase saturation in pore body
        Scalar Sn, Vp;
        std::tie(Sn, Vp) = getPoreGasInfo_(fromThroatIdx, localDofIdx);
        if (Sn > 0.0) {
            if (debugParticles_)
                std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << " has a nonwetting-saturation " << Sn << ".\n";
            bubbleCounters_.dissolvedInvaded++;
            dissolveCurrentBubble = true;
            return std::nullopt;
        }

        // 4) dissolve if ANY neighbor (including from) is invaded
        for (int throatIdx : ranked)
        {
            const auto tidx = static_cast<std::size_t>(throatIdx);
            if (isInvaded_(tidx))
            {
                // TODO: ideally, I think this check should not be necessary, but in some cases an invaded body can have a slight negative non-wetting phase saturation,
                // such that the previous condition is not reliably triggered.
                if (debugParticles_)
                    std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << ", neighboring throat " << tidx << " is invaded, dissolving bubbles in throat.\n";
                dissolveBubblesInThroat_(tidx);
                bubbleCounters_.dissolvedInvaded++; // current bubble is not in tidx, so we need to increment manually.
                dissolveCurrentBubble = true;
                return std::nullopt;
            }
        }

        if (bestThroat)
        {
            return bestThroat;
        }

        // No eligible throats found
        bubbleCounters_.stuck++;
        return std::nullopt;
    }

    bool bubbleIsInPoreBody_(std::size_t throatIdx, std::size_t localDofIdx, const ParticleData& pd, Scalar poreRadius) const // Can maybe be simplified?
    {
        const Scalar L_t = poreToPoreDistance_(throatIdx);

        // Check which end of the throat the bubble is located in,
        const auto localDofIdxS0 = problem_->localDofIdxS0(throatIdx);
        const auto localDofIdxS1 = problem_->localDofIdxS1(throatIdx);

        if (localDofIdxS0 == localDofIdx)
            return (pd.s * L_t) < poreRadius; // bubble near s=0 end
        else if (localDofIdxS1 == localDofIdx)
            return ((1.0 - pd.s) * L_t) < poreRadius; // bubble near s=1 end

        return false;
    }

    void dissolveBubblesInThroat_(std::size_t throatIdx) // The function is updated so that it could be used for any throat (not just inlet). 
    {
        const auto localDofIdxS0 = problem_->localDofIdxS0(throatIdx);
        const auto localDofIdxS1 = problem_->localDofIdxS1(throatIdx);

        const auto poreDofIdxS0 = problem_->poreDofIdxS0(throatIdx);
        const auto poreDofIdxS1 = problem_->poreDofIdxS1(throatIdx);

        struct DissolveCandidate
        {
            Particle* particle;
            std::size_t throatIdx;
            std::size_t localDofIdx;
            std::size_t poreDofIdx;
            bool directlyInInvadedThroat;
        };

        std::vector<DissolveCandidate> candidates;

        cloud_->forEachActiveParticle([&](auto& particle)
        {
            const auto id = particle.id();
            const auto& pd = data_[id];

            const auto bubbleThroatIdx = pd.elementIdx;

            // Case 1:
            // Bubble is directly associated with the invaded throat - dissolve regardless of detached state.
            if (bubbleThroatIdx == throatIdx)
            {
                const auto localDofIdx = pd.s < 0.5 ? localDofIdxS0 : localDofIdxS1;
                const auto poreDofIdx = poreDofIdx_(throatIdx, localDofIdx);

                candidates.push_back({
                    &particle,
                    throatIdx,
                    localDofIdx,
                    poreDofIdx,
                    true
                });

                return;
            }

            // Case 2:
            // Bubble is associated with another throat - dissolve it if it is non-detached and in one of the two pore bodies connected to the invaded throat.
            if (pd.detached) 
                return;

            const auto bubbleLocalDofIdxS0 = problem_->localDofIdxS0(bubbleThroatIdx);
            const auto bubbleLocalDofIdxS1 = problem_->localDofIdxS1(bubbleThroatIdx);

            const auto bubblePoreDofIdxS0 = problem_->poreDofIdxS0(bubbleThroatIdx);
            const auto bubblePoreDofIdxS1 = problem_->poreDofIdxS1(bubbleThroatIdx);

            // Check the S0-side pore body of the bubble's own throat.
            if (bubblePoreDofIdxS0 == poreDofIdxS0 || bubblePoreDofIdxS0 == poreDofIdxS1)
            {
                const auto poreRadius = poreRadius_(bubbleThroatIdx, bubbleLocalDofIdxS0);

                if (bubbleIsInPoreBody_(bubbleThroatIdx, bubbleLocalDofIdxS0, pd, poreRadius))
                {
                    candidates.push_back({
                        &particle,
                        bubbleThroatIdx,
                        bubbleLocalDofIdxS0,
                        bubblePoreDofIdxS0,
                        false
                    });

                    return;
                }
            }

            // Check the S1-side pore body of the bubble's own throat.
            if (bubblePoreDofIdxS1 == poreDofIdxS0 || bubblePoreDofIdxS1 == poreDofIdxS1)
            {
                const auto poreRadius = poreRadius_(bubbleThroatIdx, bubbleLocalDofIdxS1);

                if (bubbleIsInPoreBody_(bubbleThroatIdx, bubbleLocalDofIdxS1, pd, poreRadius))
                {
                    candidates.push_back({
                        &particle,
                        bubbleThroatIdx,
                        bubbleLocalDofIdxS1,
                        bubblePoreDofIdxS1,
                        false
                    });

                    return;
                }
            }
        });

        // iterate over candidates and dissolve them
        for (const auto& c : candidates)
        {
            auto& particle = *c.particle;
            auto& pd = data_[particle.id()];

            const Scalar bubbleMass = pd.volume * rhoG_;

            if (c.directlyInInvadedThroat)
            {
                if (debugParticles_)
                {
                    std::cout << "[Throat " << c.throatIdx << "] "
                        << "Found bubble " << particle.id()
                        << " in invaded throat, dissolving it in scv "
                        << c.localDofIdx << ".\n";
                }
            }
            else
            {
                if (debugParticles_)
                {
                    std::cout << "[Pore " << c.poreDofIdx << "] "
                        << "Found non-detached bubble " << particle.id()
                        << " in invaded pore body, associated with throat "
                        << c.throatIdx
                        << ". Dissolving it in scv "
                        << c.localDofIdx << ".\n";
                }
            }

            problem_->addGasMass(c.throatIdx, c.localDofIdx, bubbleMass);
            problem_->removeBubbleVolume(c.throatIdx, c.localDofIdx, pd.volume);

            problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;
            bubbleCounters_.dissolvedInvaded++;

            emitBubblePoreEvent_(
                BubblePoreEvent::Type::Dissolved,
                particle,
                pd,
                c.poreDofIdx,
                c.poreDofIdx,
                c.throatIdx,
                invalidIndex_
            );

            cloud_->deactivateParticle(particle);

            pd.remainingTime = 0.0;
            pd.velocity = 0.0;
            pd.volume = 0.0;
            pd.detached = false;
        }
    }

    bool poreHasInvadedThroat_(std::size_t poreDofIdx) const
    {
        if (!isInvaded_)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: isInvaded_ callback not set");

        const auto& ranked = problem_->rankedThroatsOfPore(poreDofIdx);

        for (const auto throatIdxRaw : ranked)
        {
            if (throatIdxRaw < 0)
                continue;

            const auto throatIdx = static_cast<std::size_t>(throatIdxRaw);

            if (isInvaded_(throatIdx))
                return true;
        }

        return false;
    }

    void dissolveBubblesInPore_(std::size_t poreDofIdx)
    {
        struct DissolveCandidate
        {
            Particle* particle;
            std::size_t throatIdx;
            std::size_t localDofIdx;
        };

        std::vector<DissolveCandidate> candidates;

        cloud_->forEachActiveParticle([&](auto& particle)
        {
            const auto id = particle.id();
            const auto& pd = data_[id];

            // Only dissolve bubbles that are still sitting in a pore body.
            // Detached bubbles are handled by throat movement / throat invasion logic.
            if (pd.detached)
                return;

            const auto bubbleThroatIdx = pd.elementIdx;

            // Check S0 pore body of the bubble's associated throat.
            if (problem_->poreDofIdxS0(bubbleThroatIdx) == poreDofIdx)
            {
                const auto localDofIdx = problem_->localDofIdxS0(bubbleThroatIdx);
                const auto poreRadius = poreRadius_(bubbleThroatIdx, localDofIdx);

                if (bubbleIsInPoreBody_(bubbleThroatIdx, localDofIdx, pd, poreRadius))
                {
                    candidates.push_back({&particle, bubbleThroatIdx, localDofIdx});
                    return;
                }
            }

            // Check S1 pore body of the bubble's associated throat.
            if (problem_->poreDofIdxS1(bubbleThroatIdx) == poreDofIdx)
            {
                const auto localDofIdx = problem_->localDofIdxS1(bubbleThroatIdx);
                const auto poreRadius = poreRadius_(bubbleThroatIdx, localDofIdx);

                if (bubbleIsInPoreBody_(bubbleThroatIdx, localDofIdx, pd, poreRadius))
                {
                    candidates.push_back({&particle, bubbleThroatIdx, localDofIdx});
                    return;
                }
            }
        });

        for (const auto& c : candidates)
        {
            auto& particle = *c.particle;
            auto& pd = data_[particle.id()];

            const Scalar bubbleMass = pd.volume * rhoG_;

            if (debugParticles_)
            {
                std::cout << "[Pore " << poreDofIdx << "] "
                    << "Found non-detached bubble " << particle.id()
                    << " in invaded pore body, associated with throat "
                    << c.throatIdx << ". Dissolving it in scv "
                    << c.localDofIdx << ".\n";
            }

            problem_->addGasMass(c.throatIdx, c.localDofIdx, bubbleMass);
            problem_->removeBubbleVolume(c.throatIdx, c.localDofIdx, pd.volume);

            problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;
            bubbleCounters_.dissolvedInvaded++;

            emitBubblePoreEvent_(
                BubblePoreEvent::Type::Dissolved,
                particle,
                pd,
                poreDofIdx,
                poreDofIdx,
                c.throatIdx,
                invalidIndex_
            );

            cloud_->deactivateParticle(particle);

            pd.remainingTime = 0.0;
            pd.velocity = 0.0;
            pd.volume = 0.0;
            pd.detached = false;
        }
    }

    void mergeCloseBubbles_() // todo: what about merging of bubbles if one of them is not detached yet...
    {
        // throatIdx -> list of particle ids
        std::unordered_map<std::size_t, std::vector<std::size_t>> byThroat; // TODO: can probably be optimized.
        byThroat.reserve(256);

        cloud_->forEachActiveParticle([&](auto& p){
            const auto id = p.id();
            const auto& pd = data_[id];
            if (!pd.detached) return; // only consider merging of detached bubbles
            byThroat[pd.elementIdx].push_back(id);
        });

        for (auto& [throatIdx, ids] : byThroat)
        {
            if (ids.size() < 2) continue;

            // sort bubbles by s value along the throat
            std::sort(ids.begin(), ids.end(),
                    [&](std::size_t a, std::size_t b){
                        return data_[a].s < data_[b].s;
                    });

            const Scalar L_t = poreToPoreDistance_(throatIdx);
            const Scalar r_t = throatRadius_(throatIdx);
            if (r_t <= 0.0 || L_t <= 0.0)
                throw std::runtime_error("Invalid throat length or radius in mergeCloseBubbles_");

            // sweep; when a merge happens, re-check with previous neighbor
            std::size_t i = 0;
            while (i + 1 < ids.size())
            {
                const auto idA = ids[i];
                const auto idB = ids[i+1];

                // They might have been deactivated by an earlier merge in this loop
                // (cloud API doesn't expose isActive(id), so we just proceed and
                // ensure we only deactivate via the particle handle below.)

                // particle A is smaller s value than B
                auto& pdA = data_[idA]; 
                auto& pdB = data_[idB];

                // same throat by construction, but keep it safe
                if (pdA.elementIdx != throatIdx || pdB.elementIdx != throatIdx) { ++i; continue; }

                // Distance between bubble centers, and bubble lengths
                const Scalar distance = std::abs(pdA.s - pdB.s) * L_t;
                const Scalar bubbleLengthA = BubbleModel::length(sphericalRadius_(pdA.volume), r_t);
                const Scalar bubbleLengthB = BubbleModel::length(sphericalRadius_(pdB.volume), r_t);
                const Scalar bubbleLengths = (bubbleLengthA + bubbleLengthB)/2.0;

                // crossing / overtaking detection TODO: this might even occur.
                const bool contact = distance <= bubbleLengths;
                const bool crossed = (pdA.initialS >= pdB.initialS) && (pdA.initialElementIdx == pdB.initialElementIdx); // TODO: probably should add check for upstream elements.
                if (!crossed && !contact) { ++i; continue; }

                // Choose survivor (keep the bigger bubble to minimize jitter)
                std::size_t keepId = idA;
                std::size_t killId = idB;
                if (pdB.volume > pdA.volume) { keepId = idB; killId = idA; }

                auto& keepPd = data_[keepId];
                auto& killPd = data_[killId];

                // pointers
                Particle* keepParticlePtr = nullptr;
                Particle* killParticlePtr = nullptr;

                cloud_->forEachActiveParticle([&](auto& p){
                    if (p.id() == keepId) keepParticlePtr = &p;
                    else if (p.id() == killId) killParticlePtr = &p;
                });

                const Scalar Vk = keepPd.volume;
                const Scalar Vd = killPd.volume;
                const Scalar Vnew = Vk + Vd;
                const Scalar oldKillS = killPd.s;
                const Scalar oldKeepS = keepPd.s;

                // place merged bubble at volume-weighted position in s
                keepPd.s = (Vk*oldKeepS + Vd*oldKillS) / Vnew;
                keepPd.volume = Vnew;

                const Scalar rMerged = sphericalRadius_(keepPd.volume);
                const Scalar lMerged = BubbleModel::length(rMerged, r_t);

                if (rMerged >= r_t || lMerged >= L_t)
                {
                    const auto localDofIdx = keepPd.s < 0.5 ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);
                    const Scalar bubbleMass = keepPd.volume * rhoG_;

                    if (debugParticles_)
                    {
                        std::cout << "[Throat " << throatIdx << "] Merged bubble too large, dissolving. "
                            << "r=" << rMerged << ", r_t=" << r_t
                            << ", L_b=" << lMerged << ", L_t=" << L_t << ".\n";
                    }

                    problem_->addGasMass(throatIdx, localDofIdx, bubbleMass);

                    auto removeOldBubbleVolume = [&](Scalar oldS, Scalar oldVolume)
                    {
                        const auto localDofIdx =
                            oldS < 0.5
                            ? problem_->localDofIdxS0(throatIdx)
                            : problem_->localDofIdxS1(throatIdx);

                        problem_->removeBubbleVolume(throatIdx, localDofIdx, oldVolume);
                    };

                    removeOldBubbleVolume(oldKeepS, Vk);
                    removeOldBubbleVolume(oldKillS, Vd);

                    problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;
                    bubbleCounters_.dissolvedTooBig++;

                    if (keepParticlePtr)
                        cloud_->deactivateParticle(*keepParticlePtr);

                    if (killParticlePtr)
                        cloud_->deactivateParticle(*killParticlePtr);

                    keepPd.remainingTime = 0.0;
                    killPd.remainingTime = 0.0;
                    keepPd.volume = 0.0;
                    killPd.volume = 0.0;

                    ids.erase(ids.begin() + i, ids.begin() + i + 2);
                    if (i > 0) --i;
                    continue;
                }

                keepPd.velocity = bubbleVelocityModel_(throatIdx, keepPd.volume); // use initial throat to avoid throat changing issues.

                // remainingTime: set the remainingTime from the volume-weighted values
                keepPd.remainingTime = (Vk * keepPd.remainingTime + Vd*killPd.remainingTime) / Vnew;

                if (!(keepPd.volume > 0.0) || !std::isfinite(keepPd.volume))
                    throw std::runtime_error("Invalid merged bubble volume");

                // Move stored bubble volumes if one of the old bubble volumes was in a different pore half than the final merged bubble
                const bool keepWasS0 = oldKeepS < 0.5;
                const bool killWasS0 = oldKillS < 0.5;
                const bool finalIsS0 = keepPd.s < 0.5;

                Scalar moveS0ToS1 = 0.0;
                Scalar moveS1ToS0 = 0.0;

                if (finalIsS0)
                {
                    if (!keepWasS0) moveS1ToS0 += Vk;
                    if (!killWasS0) moveS1ToS0 += Vd;
                }
                else
                {
                    if (keepWasS0) moveS0ToS1 += Vk;
                    if (killWasS0) moveS0ToS1 += Vd;
                }

                const auto localDofIdxS0 = problem_->localDofIdxS0(throatIdx);
                const auto localDofIdxS1 = problem_->localDofIdxS1(throatIdx);

                const auto poreDofIdxS0 = poreDofIdx_(throatIdx, localDofIdxS0);
                const auto poreDofIdxS1 = poreDofIdx_(throatIdx, localDofIdxS1);

                if (moveS0ToS1 > 0.0)
                {
                    problem_->moveBubbleVolume(
                        throatIdx,
                        localDofIdxS0,
                        localDofIdxS1,
                        moveS0ToS1
                    );

                    emitBubblePoreEvent_(
                        BubblePoreEvent::Type::ChangedPore,
                        keepId,
                        moveS0ToS1,
                        poreDofIdxS0,
                        poreDofIdxS1,
                        throatIdx,
                        throatIdx
                    );

                    if (debugParticles_)
                        std::cout << "[Throat " << throatIdx << "] Merge moved volume " << moveS0ToS1 << " from S0 to S1.\n";
                }

                if (moveS1ToS0 > 0.0)
                {
                    problem_->moveBubbleVolume(
                        throatIdx,
                        localDofIdxS1,
                        localDofIdxS0,
                        moveS1ToS0
                    );

                    emitBubblePoreEvent_(
                        BubblePoreEvent::Type::ChangedPore,
                        keepId,
                        moveS1ToS0,
                        poreDofIdxS1,
                        poreDofIdxS0,
                        throatIdx,
                        throatIdx
                    );

                    if (debugParticles_)
                        std::cout << "[Throat " << throatIdx << "] Merge moved volume " << moveS1ToS0 << " from S1 to S0.\n";
                }

                // update global position of survivor and remove killed bubble
                if (keepParticlePtr)
                    updateGlobalBubblePosition_(*keepParticlePtr, keepPd);

                if (killParticlePtr)
                    cloud_->deactivateParticle(*killParticlePtr);

                killPd.remainingTime = 0.0;
                killPd.volume = 0.0;
                bubbleCounters_.merged++;

                const auto oldKeepLocalDofIdx = oldKeepS < 0.5 ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);
                const auto oldKillLocalDofIdx = oldKillS < 0.5 ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);
                const auto newLocalDofIdx = keepPd.s < 0.5 ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);

                if (debugParticles_)
                {
                    std::cout << "[Throat " << throatIdx << "] "
                        << "Merged bubbles: keep=" << keepId
                        << ", kill=" << killId
                        << ", contact=" << std::boolalpha << contact
                        << ", crossed=" << crossed
                        << ", oldKeepS=" << oldKeepS
                        << ", oldKillS=" << oldKillS
                        << ", newS=" << keepPd.s
                        << ", oldKeepScv=" << oldKeepLocalDofIdx
                        << ", oldKillScv=" << oldKillLocalDofIdx
                        << ", newScv=" << newLocalDofIdx
                        << ", Vk=" << Vk
                        << ", Vkill=" << Vd
                        << ", Vnew=" << Vnew
                        << ".\n";
                }

                // TODO: NEED TO HANDLE LOGIC
                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Merged,
                    keepId,
                    keepPd.volume,
                    invalidIndex_,
                    invalidIndex_,
                    throatIdx,
                    throatIdx
                );

                // Remove killed id from list and step back one position to catch chain merges
                ids.erase(ids.begin() + (keepId == idA ? (i+1) : i));
                if (i > 0) --i;
            }
        }
    }

    void constructBubbleThroatState_()
    {
        const auto numThroats = gridGeometry1D_->gridView().size(0);

        std::vector<bool> bubblesInThroat(numThroats, false);
        std::vector<Scalar> viscousPressureDrop(numThroats, 0.0);
        std::vector<Scalar> conductanceRatio(numThroats, 1.0);
        std::vector<Scalar> totalExcessLength(numThroats, 0.0);

        cloud_->forEachActiveParticle([&](const auto& p)
        {
            const auto& pd = data_[p.id()];
            if (!pd.detached)
                return;

            const auto throatIdx = pd.elementIdx;

            if (throatIdx >= numThroats)
                DUNE_THROW(Dune::InvalidStateException, "Invalid throat index in particle data");

            const Scalar rBubble = sphericalRadius_(pd.volume);
            const Scalar Rt = throatRadius_(throatIdx);
            const Scalar g = problem_->gAligned(throatIdx);

            bubblesInThroat[throatIdx] = true;
            viscousPressureDrop[throatIdx] += BubbleModel::NoSlip::viscousPressure(rBubble, Rt, g, drho_);
            totalExcessLength[throatIdx] += BubbleModel::NoSlip::excessLength(rBubble, Rt);
        });

        // Convert the accumulated excess length into one conductance ratio for each throat:
        // c_b = L / (L + sum_i E_i)
        for (std::size_t throatIdx = 0; throatIdx < numThroats; ++throatIdx)
        {
            if (!bubblesInThroat[throatIdx])
                continue;

            const Scalar Lt = throatLength_(throatIdx); // conductance ratio must use the throat length, not the poreToPore distance
            const Scalar E = totalExcessLength[throatIdx];
            conductanceRatio[throatIdx] = Lt / (Lt + E);

            if (!std::isfinite(conductanceRatio[throatIdx]) || conductanceRatio[throatIdx] <= 0.0 || conductanceRatio[throatIdx] > 1.0)
                DUNE_THROW(Dune::InvalidStateException, "constructBubbleThroatState_: invalid combined conductance ratio.");
        }

        problem_->setBubbleThroatState(
            std::move(bubblesInThroat),
            std::move(viscousPressureDrop),
            std::move(conductanceRatio)
        );
    }

    // Bubble velocity model: background-water advection + buoyant HR contribution,
    Scalar bubbleVelocityModel_(std::size_t throatIdx, Scalar V_b) const
    {
        if (fixedBubbleVelocity_ != 0.0)
            return fixedBubbleVelocity_;

        const Scalar r_b = sphericalRadius_(V_b);
        const Scalar r_t = throatRadius_(throatIdx);
        if (r_b <= 0.0 || V_b <= 0.0 || r_t <= 0.0)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: bubbleVelocityModel got invalid input!");

        const Scalar A_t = (2.0*r_t) * (2.0*r_t);

        Scalar uBuoy = 0.0;
        Scalar uAdv  = 0.0;
        if (useBuoyancy_)
        {
            const Scalar g = problem_->gAligned(throatIdx);
            uBuoy = BubbleModel::buoyancyVelocity(r_b, r_t, g, drho_, muL_, muG_);
        }
        
        if (useAdvection_)
        {
            if (!getWettingThroatFlux_)
                DUNE_THROW(Dune::Exception, "ParticleAlgorithm: getWettingThroatFlux_ callback not set");

            // qW must be signed from S0 -> S1, same orientation as pd.s increasing.
            const Scalar qW = getWettingThroatFlux_(throatIdx);
            const Scalar uW = qW / A_t;
            uAdv = BubbleModel::advectionVelocity(r_b, r_t, uW);
        }

        const Scalar uTot = uBuoy + uAdv;
        return uTot;
    }

    Scalar bubbleBuoyancyVelocity_(std::size_t throatIdx, Scalar V_b) const // TODO: Rewrite to merge with the full function.
    {
        if (!useBuoyancy_)
            return 0.0;

        const Scalar r_b = sphericalRadius_(V_b);
        const Scalar r_t = throatRadius_(throatIdx);

        if (r_b <= 0.0 || V_b <= 0.0 || r_t <= 0.0)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: bubbleBuoyancyVelocity_ got invalid input!");

        const Scalar g = problem_->gAligned(throatIdx);
        return BubbleModel::buoyancyVelocity(r_b, r_t, g, drho_, muL_, muG_);
    }

    void emitBubblePoreEvent_(BubblePoreEvent::Type type,
                          const Particle& particle,
                          const ParticleData& pd,
                          std::size_t fromPore,
                          std::size_t toPore,
                          std::size_t fromThroat,
                          std::size_t toThroat) const
    {
        if (!bubblePoreEventCallback_)
            return;
        if (!particleLogging_)
            return;

        BubblePoreEvent ev;
        ev.type = type;
        ev.bubbleId = particle.id();
        ev.volume = pd.volume;
        ev.fromPore = fromPore;
        ev.toPore = toPore;
        ev.fromThroat = fromThroat;
        ev.toThroat = toThroat;
        ev.dt = fullDt_;
        ev.remainingTime = pd.remainingTime;

        ev.velocity = std::numeric_limits<Scalar>::quiet_NaN();

        if (type == BubblePoreEvent::Type::Moving)
            ev.velocity = pd.velocity;

        bubblePoreEventCallback_(ev);
    }

    void emitBubblePoreEvent_(BubblePoreEvent::Type type, // TODO: make all emits use this one?
                          std::size_t bubbleId,
                          Scalar volume,
                          std::size_t fromPore,
                          std::size_t toPore,
                          std::size_t fromThroat,
                          std::size_t toThroat,
                          Scalar velocity = std::numeric_limits<Scalar>::quiet_NaN()) const
    {
        if (!bubblePoreEventCallback_)
            return;
        if (!particleLogging_)
            return;

        BubblePoreEvent ev;
        ev.type = type;
        ev.bubbleId = bubbleId;
        ev.volume = volume;
        ev.fromPore = fromPore;
        ev.toPore = toPore;
        ev.fromThroat = fromThroat;
        ev.toThroat = toThroat;
        ev.dt = fullDt_;
        ev.remainingTime = 0.0;
        ev.velocity = velocity;

        bubblePoreEventCallback_(ev);
    }

    void initializeData_()
    {
        // pool of inactive particles
        const auto poolSize = getParam<std::size_t>("Particles.TotalParticles");
        cloud_->resize(poolSize);
        data_.resize(poolSize);
    }

    std::size_t poreDofIdx_(std::size_t throatIdx, std::size_t localDofIdx) const
    {
        const auto s0 = problem_->localDofIdxS0(throatIdx);
        const auto s1 = problem_->localDofIdxS1(throatIdx);

        if (localDofIdx == s0) return problem_->poreDofIdxS0(throatIdx);
        if (localDofIdx == s1) return problem_->poreDofIdxS1(throatIdx);

        DUNE_THROW(Dune::InvalidStateException, "ParticleAlgorithm::poreDofIdx_(): invalid localDofIdx");
    }

    void updateGlobalBubblePosition_(Particle& particle, const ParticleData& pd) const
    {
        const auto throatIdx = pd.elementIdx;
        const Scalar L = poreToPoreDistance_(throatIdx);

        GlobalPosition x = problem_->throatX0(throatIdx);
        x.axpy(pd.s * L, problem_->throatDirUp(throatIdx)); // x = x0 + (s*L)*dirUp
        particle.setPosition(x);
    }

    void cacheGeometryRadii_()
    {
        const auto numThroats = gridGeometry1D_->gridView().size(0);

        throatRadiusCached_.assign(numThroats, 0.0);
        poreRadiusCached_.assign(numThroats, {0.0, 0.0});

        auto fvGeometry = localView(*gridGeometry1D_);

        for (const auto& element : elements(gridGeometry1D_->gridView()))
        {
            const auto throatIdx = gridGeometry1D_->elementMapper().index(element);

            struct DummyElemVolVars {} dummyVolVars;
            throatRadiusCached_[throatIdx] =
                spatialParams_->throatInscribedRadius(element, dummyVolVars);

            fvGeometry.bind(element);

            for (const auto& scv : scvs(fvGeometry))
            {
                struct DummyElemSol {} dummySol;

                const auto localDofIdx = scv.localDofIndex();

                if (localDofIdx >= 2)
                    DUNE_THROW(Dune::InvalidStateException,
                            "Unexpected localDofIdx in cacheGeometryRadii_");

                poreRadiusCached_[throatIdx][localDofIdx] =
                    spatialParams_->poreInscribedRadius(element, scv, dummySol);
            }
        }
    }

    Scalar throatRadius_(std::size_t throatIdx) const
    {
        return throatRadiusCached_[throatIdx];
    }

    Scalar poreRadius_(std::size_t throatIdx, std::size_t localDofIdx) const
    {
        if (localDofIdx >= 2)
            DUNE_THROW(Dune::InvalidStateException, "poreRadius_: invalid localDofIdx");

        return poreRadiusCached_[throatIdx][localDofIdx];
    }

    Scalar sphericalRadius_(Scalar V) const { return std::cbrt((3.0 * V) / (4.0 * M_PI)); }
    Scalar sphericalVolume_(Scalar r) const { return (4.0/3.0) * M_PI * r*r*r; }

private:
    std::shared_ptr<const GG1D> gridGeometry1D_;
    std::shared_ptr<Cloud> cloud_;
    std::shared_ptr<const SpatialParams> spatialParams_;
    std::shared_ptr<Problem> problem_;
    std::vector<ParticleData> data_;
    InvadedCallback isInvaded_;
    PoreGasInfoCallback getPoreGasInfo_;
    BubblePoreEventCallback bubblePoreEventCallback_;
    ThroatGeometryCallback throatLength_;
    ThroatGeometryCallback poreToPoreDistance_;
    ThroatFluxCallback getWettingThroatFlux_;
    bool doActivateParticlesAtInlet_ = true;
    bool randomSource_, singleInjection_;
    std::unordered_set<std::size_t> spawnedInletPores_;
    bool useBuoyancy_, useAdvection_, particleLogging_;
    bool debugParticles_ = false;
    std::vector<Scalar> throatRadiusCached_;
    std::vector<std::array<Scalar, 2>> poreRadiusCached_;
    Scalar fixedBubbleVelocity_, fixedBubbleSize_;
    Scalar injectionProbability_;
    Scalar muL_, muG_, rhoL_, rhoG_, drho_;
    std::unordered_set<std::size_t> previousInvadedThroatBubbleIds_;
    std::unordered_set<std::size_t> currentInvadedThroatBubbleIds_;
    Scalar oxygenFlux_, clSurfaceArea_, sourceDensity_, reactionRatio_, detachmentRadius_, detachmentVolume_;
    Scalar fullDt_ = 0.0;
    mutable std::mt19937 rndGen_;
    BubbleCounters bubbleCounters_;
};

} // end namespace Dumux

#endif