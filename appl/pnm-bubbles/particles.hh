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
#include <tuple>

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
    using ThroatPressureDropCallback = std::function<Scalar(std::size_t)>;  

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
        bool stuck = false; // whether the bubble is stuck in the pore or throat
    };

    struct BubbleCounters
    {
        std::size_t created = 0;
        std::size_t multipleThroatJumps = 0;
        std::size_t merged = 0;
        std::size_t dissolvedInvaded = 0;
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
        bool sameStuckState = true;

        Scalar maxGlobalPositionError = 0.0;
        Scalar maxVelocityError = 0.0;
    };

    struct NextThroatChoice
    {
        std::size_t throatIdx;
        Scalar entryS;
        Scalar uAway;

        Scalar drivingPressure;
        Scalar capillaryEntryPressure;

        bool requiresDeformation;
        bool canEnter;
    };

    public:
    enum class DestructiveEventType
    {
        DissolveInvaded,
        DissolveTooBig,
        Exit,
        Merge,
        Stuck
    };

    struct DestructiveEvent
    {
        DestructiveEventType type;
        std::size_t bubbleId;
        std::size_t otherBubbleId = invalidIndex_;
        std::size_t throatIdx = invalidIndex_;
        std::size_t localDofIdx = invalidIndex_;
        std::size_t otherThroatIdx = invalidIndex_;
        std::size_t sharedPoreIdx = invalidIndex_;

        bool operator==(const DestructiveEvent& other) const
        {
            return std::tie(type, bubbleId, otherBubbleId, throatIdx, localDofIdx, otherThroatIdx, sharedPoreIdx)
                == std::tie(other.type, other.bubbleId, other.otherBubbleId, other.throatIdx, other.localDofIdx, other.otherThroatIdx, other.sharedPoreIdx);
        }

        bool operator<(const DestructiveEvent& other) const
        {
            return std::tie(type, bubbleId, otherBubbleId, throatIdx, localDofIdx, otherThroatIdx, sharedPoreIdx)
                < std::tie(other.type, other.bubbleId, other.otherBubbleId, other.throatIdx, other.localDofIdx, other.otherThroatIdx, other.sharedPoreIdx);
        }
    };

    using DestructiveEvents = std::vector<DestructiveEvent>;

    static const char* destructiveEventName(DestructiveEventType type)
    {
        switch (type)
        {
            case DestructiveEventType::DissolveInvaded: return "dissolve-invaded";
            case DestructiveEventType::DissolveTooBig: return "dissolve-too-big";
            case DestructiveEventType::Exit: return "exit";
            case DestructiveEventType::Merge: return "merge";
            case DestructiveEventType::Stuck: return "stuck";
        }
        return "unknown";
    }

    static bool destructiveEventsResolved(const DestructiveEvents& selectedEvents,
                                          const DestructiveEvents& appliedEvents)
    {
        const auto terminalEventAppliedFor = [&](std::size_t bubbleId)
        {
            return std::any_of(
                appliedEvents.begin(),
                appliedEvents.end(),
                [bubbleId](const auto& appliedEvent)
                {
                    return appliedEvent.bubbleId == bubbleId
                        && isTerminalDestructiveEvent_(appliedEvent.type);
                }
            );
        };

        return std::all_of(
            selectedEvents.begin(),
            selectedEvents.end(),
            [&](const auto& selectedEvent)
            {
                const bool appliedExactly = std::any_of(
                    appliedEvents.begin(),
                    appliedEvents.end(),
                    [&](const auto& appliedEvent)
                    {
                        return appliedEvent == selectedEvent;
                    }
                );

                if (appliedExactly)
                    return true;

                if (terminalEventAppliedFor(selectedEvent.bubbleId))
                    return true;

                return selectedEvent.type == DestructiveEventType::Merge
                    && terminalEventAppliedFor(selectedEvent.otherBubbleId);
            }
        );
    }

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
        surfaceTension_ = getParam<Scalar>("SpatialParams.SurfaceTension");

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
        debugParticlesInjection_ = getParam<bool>("Output.DebugParticlesInjection", false);

        // calculate detachment radius
        const Scalar contactRadius = getParam<Scalar>("Component.ContactRadius");
        const Scalar fixedDetachmentRadius = getParam<Scalar>("Component.FixedDetachmentRadius", 0.0);
        const Scalar gForce = getParam<Scalar>("Problem.gForce");
        
        if (fixedDetachmentRadius != 0.0)
            detachmentRadius_ = fixedDetachmentRadius;
        else if (gForce > 0.0)
            detachmentRadius_ = std::pow((3*contactRadius*surfaceTension_ / (2*gForce*9.81*(rhoL_ - rhoG_))), 1.0/3.0);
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
    void run(const double dt, const double fullDt, DestructiveEvents selectedDestructiveEvents = {})
    {
        normalizeDestructiveEvents_(selectedDestructiveEvents);
        selectedDestructiveEvents_ = std::move(selectedDestructiveEvents);
        predictedDestructiveEvents_.clear();
        resolvedDestructiveEvents_.clear();
        mergedSurvivorByBubbleId_.clear();

        data_.resize(cloud_->size(false));
        fullDt_ = fullDt; //TODO: CAN THIS BE REMOVED?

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

        predictMergeEvents_(); // predict potential merge events after moving the particles

        // apply the events from the previous outer iteration.
        applySelectedMergeEvents_(); // topological changes due to merges are applied first
        applySelectedDestructiveEvents_(); // destructive events are applied after merges

        // construct the bubble-throat state after applying all events
        constructBubbleThroatState_();

        normalizeDestructiveEvents_(predictedDestructiveEvents_);
        normalizeDestructiveEvents_(resolvedDestructiveEvents_);
    }

    void setInvadedCallback(InvadedCallback f) { isInvaded_ = std::move(f); }
    void setGetPoreGasInfoCallback(PoreGasInfoCallback cb) { getPoreGasInfo_ = std::move(cb); }
    void setThroatLengthCallback(ThroatGeometryCallback cb) { throatLength_ = std::move(cb); }
    void setPoreToPoreDistanceCallback(ThroatGeometryCallback cb) { poreToPoreDistance_ = std::move(cb); }
    void setWettingThroatFluxCallback(ThroatFluxCallback cb) { getWettingThroatFlux_ = std::move(cb); }
    void setThroatPressureDropCallback(ThroatPressureDropCallback cb){ getThroatPressureDrop_ = std::move(cb); }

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
    const DestructiveEvents& predictedDestructiveEvents() const { return predictedDestructiveEvents_; }
    const DestructiveEvents& appliedDestructiveEvents() const { return resolvedDestructiveEvents_; }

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
            Moving,
            Stuck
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

    void restoreCloud(const CloudState& state, bool rebuildBubbleThroatState = true)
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

        if (rebuildBubbleThroatState)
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

            if (pdA.stuck != pdB.stuck)
                result.sameStuckState = false;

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
    static void normalizeDestructiveEvents_(DestructiveEvents& events) // sort and ensure there are no duplicate events.
    {
        std::sort(events.begin(), events.end());
        events.erase(std::unique(events.begin(), events.end()), events.end());
    }

    void predictDestructiveEvent_(DestructiveEvent event) // add an event to the list of predicted destructive events.
    {
        predictedDestructiveEvents_.push_back(event);
    }

    bool destructiveEventPredicted_(const DestructiveEvent& event) const // check if a specific event has been predicted.
    {
        return std::find(
            predictedDestructiveEvents_.begin(),
            predictedDestructiveEvents_.end(),
            event
        ) != predictedDestructiveEvents_.end();
    }

    static bool isTerminalDestructiveEvent_(DestructiveEventType type)
    {
        return type == DestructiveEventType::DissolveInvaded
            || type == DestructiveEventType::DissolveTooBig
            || type == DestructiveEventType::Exit;
    }

    bool terminalEventPredictedFor_(std::size_t bubbleId) const
    {
        return std::any_of(
            predictedDestructiveEvents_.begin(),
            predictedDestructiveEvents_.end(),
            [bubbleId](const auto& event)
            {
                return event.bubbleId == bubbleId && isTerminalDestructiveEvent_(event.type);
            }
        );
    }

    std::size_t mergedSurvivor_(std::size_t bubbleId) const // get the survivor bubble ID for a given bubble ID, considering any merges.
    {
        auto survivorId = bubbleId;
        while (true)
        {
            const auto it = mergedSurvivorByBubbleId_.find(survivorId);
            if (it == mergedSurvivorByBubbleId_.end() || it->second == survivorId)
                return survivorId;
            survivorId = it->second;
        }
    }

    void applySelectedDestructiveEvents_() // apply all selected destructive events to the particle cloud.
    {
        std::unordered_set<std::size_t> handledSurvivors;

        for (const auto& selectedEvent : selectedDestructiveEvents_)
        {
            // skip merge events and events that were not predicted
            if (selectedEvent.type == DestructiveEventType::Merge
                || !destructiveEventPredicted_(selectedEvent))
                continue;

            // get the survivor ID for the bubble involved in the selected destructive event
            const auto survivorId = mergedSurvivor_(selectedEvent.bubbleId);
            if (handledSurvivors.count(survivorId))
            {
                // if this survivor has already been handled, skip to the next event
                resolvedDestructiveEvents_.push_back(selectedEvent);
                continue;
            }

            // find the particle corresponding to the survivor ID
            Particle* particle = nullptr;
            cloud_->forEachActiveParticle([&](auto& candidate)
            {
                if (candidate.id() == survivorId)
                    particle = &candidate;
            });

            if (!particle)
                continue;

            auto& pd = data_[survivorId];
            // If this bubble was absorbed into an already-stuck merge survivor,
            // its old Stuck event is superseded by the existing stuck entrance.
            if (selectedEvent.type == DestructiveEventType::Stuck
                && survivorId != selectedEvent.bubbleId
                && pd.stuck)
            {
                if (debugParticles_)
                    std::cout << "[Destructive event] Stuck event for absorbed bubble " << selectedEvent.bubbleId
                        << " superseded by already-stuck merge survivor " << survivorId << ".\n";

                resolvedDestructiveEvents_.push_back(selectedEvent);
                continue;
            }

            // check if the particle is actually located in the throat specified by the destructive event
            if (pd.elementIdx != selectedEvent.throatIdx)
            {
                if (debugParticles_)
                    std::cout << "[Destructive event] Particle " << survivorId <<
                                " is not in the expected throat " << selectedEvent.throatIdx <<
                                ". Skipping event.\n";
                continue;
            }

            const auto localDofIdx = pd.s < 0.5 ? problem_->localDofIdxS0(pd.elementIdx) : problem_->localDofIdxS1(pd.elementIdx);

            if (selectedEvent.type == DestructiveEventType::Stuck)
            {
                const auto targetThroatIdx = selectedEvent.otherThroatIdx;
                const auto sharedPoreIdx = selectedEvent.sharedPoreIdx;

                if (targetThroatIdx == invalidIndex_ || sharedPoreIdx == invalidIndex_)
                    DUNE_THROW(Dune::InvalidStateException, "Stuck event is missing target throat or shared pore");

                Scalar targetS;
                std::size_t targetLocalDofIdx;

                if (problem_->poreDofIdxS0(targetThroatIdx) == sharedPoreIdx)
                {
                    targetS = 0.0;
                    targetLocalDofIdx = problem_->localDofIdxS0(targetThroatIdx);
                }
                else if (problem_->poreDofIdxS1(targetThroatIdx) == sharedPoreIdx)
                {
                    targetS = 1.0;
                    targetLocalDofIdx = problem_->localDofIdxS1(targetThroatIdx);
                }
                else
                    DUNE_THROW(Dune::InvalidStateException, "Stuck-event target throat is not connected to shared pore");

                // Transfer the bubble representation from the old SCV to the new SCV
                // This does not contribute to the bubble counterflux.
                if (pd.elementIdx != targetThroatIdx || localDofIdx != targetLocalDofIdx)
                {
                    problem_->removeBubbleVolume(pd.elementIdx, localDofIdx, pd.volume);
                    problem_->addBubbleVolume(targetThroatIdx, targetLocalDofIdx, pd.volume);
                }

                pd.elementIdx = targetThroatIdx;
                pd.s = targetS;
                pd.velocity = 0.0;
                pd.remainingTime = 0.0;
                pd.detached = true;
                pd.stuck = true;

                updateGlobalBubblePosition_(*particle, pd);

                bubbleCounters_.stuck++;

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Stuck,
                    *particle,
                    pd,
                    sharedPoreIdx,
                    sharedPoreIdx,
                    selectedEvent.throatIdx,
                    targetThroatIdx
                );

                handledSurvivors.insert(survivorId);
                resolvedDestructiveEvents_.push_back(selectedEvent);
                continue;
            }
            else if (selectedEvent.type == DestructiveEventType::Exit)
            {
                if (!problem_->isOutletThroat(pd.elementIdx) || pd.s < 1.0)
                {
                    if (debugParticles_)
                        std::cout << "[Destructive event] Particle " << survivorId <<
                                    " is attempting to exit through a non-outlet throat or has not reached the end of the throat. Skipping event.\n";
                    continue;
                }

                const Scalar bubbleMass = pd.volume * rhoG_;
                problem_->gasStats().bubbleGasExitedTopMass += bubbleMass;
                bubbleCounters_.exited++;

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Exited,
                    *particle,
                    pd,
                    poreDofIdx_(pd.elementIdx, localDofIdx),
                    invalidIndex_,
                    pd.elementIdx,
                    invalidIndex_
                );

                problem_->removeBubbleVolume(pd.elementIdx, localDofIdx, pd.volume);
            }
            else if (selectedEvent.type == DestructiveEventType::DissolveTooBig || selectedEvent.type == DestructiveEventType::DissolveInvaded)
            {
                const Scalar bubbleMass = pd.volume * rhoG_;
                problem_->addGasMass(pd.elementIdx, localDofIdx, bubbleMass);
                problem_->removeBubbleVolume(pd.elementIdx, localDofIdx, pd.volume);
                problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;

                if (selectedEvent.type == DestructiveEventType::DissolveTooBig)
                    bubbleCounters_.dissolvedTooBig++;
                else
                    bubbleCounters_.dissolvedInvaded++;

                const auto poreDofIdx = poreDofIdx_(pd.elementIdx, localDofIdx);
                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Dissolved,
                    *particle,
                    pd,
                    poreDofIdx,
                    poreDofIdx,
                    pd.elementIdx,
                    invalidIndex_
                );
            }
            else
                throw std::runtime_error("UNHANDLED DESTRUCTIVE EVENT TYPE!");

            cloud_->deactivateParticle(*particle);
            pd.remainingTime = 0.0;
            pd.velocity = 0.0;
            pd.volume = 0.0;
            pd.detached = false;
            pd.stuck = false;

            handledSurvivors.insert(survivorId);
            resolvedDestructiveEvents_.push_back(selectedEvent);
        }
    }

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
                        if (debugParticlesInjection_)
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
                        if (debugParticlesInjection_)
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
                            if (debugParticlesInjection_)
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
                            predictDestructiveEvent_({
                                DestructiveEventType::DissolveTooBig,
                                existingParticle->id(),
                                invalidIndex_,
                                throatIdx,
                                localDofIdx
                            });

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
                    pd.initialElementIdx = throatIdx;
                    pd.initialS = 0.0;
                    pd.velocity = 0.0;
                    pd.stuck = false;
                    pd.detached = false;
                    Scalar bubbleRadius = sphericalRadius_(sourceVolume);

                    if (sourceVolume < detachmentVolume_)
                    {
                        pd.volume = sourceVolume;
                        pd.remainingTime = 0.0;
                        pd.detached = false;
                        growthTime = 0.0;
                        if (debugParticlesInjection_)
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
                        predictDestructiveEvent_({
                            DestructiveEventType::DissolveTooBig,
                            particle.id(),
                            invalidIndex_,
                            throatIdx,
                            localDofIdx
                        });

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
                pd.stuck = false;
                pd.detached = false;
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

        if (pd.detached && pd.remainingTime > 0.0)
        {
            if (predictDissolveTooBigIfNeeded_(particle.id(), pd))
            {
                updateGlobalBubblePosition_(particle, pd);
                return;
            }
        }

        // first check if stuck bubbles should be dissolved or made mobile.
        if (pd.stuck && pd.detached && pd.remainingTime > 0.0)
        {
            const auto throatIdx = pd.elementIdx;
            const auto localDofIdx = pd.s <= 0.0 ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);

            if (isInvaded_(throatIdx))
            {
                predictDestructiveEvent_({
                    DestructiveEventType::DissolveInvaded,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,
                    localDofIdx
                });

                pd.remainingTime = 0.0;
                pd.velocity = 0.0;
                return;
            }

            std::size_t poreDofIdx;

            if (pd.s <= 0.0)
                poreDofIdx = problem_->poreDofIdxS0(throatIdx);
            else if (pd.s >= 1.0)
                poreDofIdx = problem_->poreDofIdxS1(throatIdx);
            else
                DUNE_THROW(Dune::InvalidStateException, "Stuck bubble is not located at a throat entrance");

            const auto entry = evaluateThroatChoice_(throatIdx, poreDofIdx, pd.volume );

            if (!entry.canEnter)
            {
                pd.velocity = 0.0;
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            if (debugParticles_)
                std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id() << " overcame entry pressure and became mobile.\n";
            pd.stuck = false;
        }

        // loop over non-stuck bubbles and move them.
        while (pd.remainingTime > 0.0 && pd.detached && !pd.stuck)
        {
            if (predictDissolveTooBigIfNeeded_(particle.id(), pd))
            {
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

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
            if (isInvaded_(throatIdx))
            {
                predictDestructiveEvent_({
                    DestructiveEventType::DissolveInvaded,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,
                    localDofIdx
                });

                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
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
                predictDestructiveEvent_({
                    DestructiveEventType::Exit,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,
                    localDofIdx
                });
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
            DestructiveEventType dissolutionType = DestructiveEventType::DissolveInvaded;
            const auto next = pickNextThroat_(
                throatIdx,
                localDofIdx,
                poreDofIdx,
                pd.volume,
                dissolveCurrentBubble,
                dissolutionType
            );
            if (!next && dissolveCurrentBubble)
            {
                predictDestructiveEvent_({
                    dissolutionType,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,
                    localDofIdx
                });
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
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

            if (next && !next->canEnter)
            {
                if (debugParticles_)
                {
                    std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id()
                        << " cannot enter preferred throat " << next->throatIdx
                        << ". Driving pressure=" << next->drivingPressure
                        << " Pa, required capillary pressure=" << next->capillaryEntryPressure
                        << " Pa, uAway=" << next->uAway << ". Predicting stuck event.\n";
                }

                predictDestructiveEvent_({
                    DestructiveEventType::Stuck,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,              // current/source throat
                    localDofIdx,            // source SCV at shared pore
                    next->throatIdx,        // preferred throat
                    poreDofIdx              // shared pore
                });

                pd.remainingTime = 0.0;
                pd.velocity = 0.0;

                updateGlobalBubblePosition_(particle, pd);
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

            // move bubble volume to the next SCV, without any counterflux.
            const auto nextLocalDofIdx = entryS == 0.0
                ? problem_->localDofIdxS0(nextThroatIdx)
                : problem_->localDofIdxS1(nextThroatIdx);

            if (nextThroatIdx != throatIdx)
            {
                problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume);
                problem_->addBubbleVolume(nextThroatIdx, nextLocalDofIdx, pd.volume);
            }

            pd.elementIdx = nextThroatIdx;
            pd.s = entryS;
            pd.stuck = false;
            updateGlobalBubblePosition_(particle, pd);

            // loop continues with leftover remainingTime in the while loop
        }
    }

    NextThroatChoice evaluateThroatChoice_(
    std::size_t throatIdx,
    std::size_t poreDofIdx,
    Scalar bubbleVolume) const
    {
        if (!getThroatPressureDrop_)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: getThroatPressureDrop_ callback not set");

        const Scalar r_b = sphericalRadius_(bubbleVolume);
        const Scalar r_t = throatRadius_(throatIdx);
        const Scalar L_t = poreToPoreDistance_(throatIdx);

        // S0 -> S1 quantities
        const Scalar gS0ToS1 = problem_->gAligned(throatIdx);
        const Scalar deltaPS0ToS1 = getThroatPressureDrop_(throatIdx);
        const Scalar uS0ToS1 = bubbleVelocityModel_(throatIdx, bubbleVolume);

        Scalar entryS;
        Scalar uAway;
        Scalar gAway;
        Scalar deltaPAway;

        if (problem_->poreDofIdxS0(throatIdx) == poreDofIdx)
        {
            entryS = 0.0;
            uAway = uS0ToS1;
            gAway = gS0ToS1;
            deltaPAway = deltaPS0ToS1;
        }
        else if (problem_->poreDofIdxS1(throatIdx) == poreDofIdx)
        {
            entryS = 1.0;
            uAway = -uS0ToS1;
            gAway = -gS0ToS1;
            deltaPAway = -deltaPS0ToS1;
        }
        else
            DUNE_THROW(Dune::InvalidStateException, "evaluateThroatChoice_: throat is not connected to pore");

        // Pressure forcing in the direction away from the current pore.
        const Scalar hydrostaticPressureAway = rhoL_ * gAway * L_t;
        const Scalar dynamicPressureAway = deltaPAway - hydrostaticPressureAway;
        const Scalar gravityPressure = drho_ * gAway * L_t;
        const Scalar drivingPressure = dynamicPressureAway + gravityPressure;

        const Scalar effectiveThroatRadius = r_t*0.99;
        const bool requiresDeformation = r_b > effectiveThroatRadius;

        Scalar capillaryEntryPressure = 0.0;

        if (requiresDeformation)
        {
            capillaryEntryPressure = 2.0 * surfaceTension_ * (1.0/effectiveThroatRadius - 1.0/r_b);
        }

        // The bubble must first have a velocity pointing away from the pore.
        // If deformation is required, the pressure forcing must additionally overcome the increase in capillary pressure.
        const bool canEnter = uAway > 0.0 && (!requiresDeformation || drivingPressure >= capillaryEntryPressure);

        return NextThroatChoice{
            throatIdx,
            entryS,
            uAway,
            drivingPressure,
            capillaryEntryPressure,
            requiresDeformation,
            canEnter
        };
    }

    std::optional<NextThroatChoice>
    pickNextThroat_(std::size_t fromThroatIdx,
                    std::size_t localDofIdx,
                    std::size_t poreDofIdx,
                    Scalar bubbleVolume,
                    bool& dissolveCurrentBubble,
                    DestructiveEventType& dissolutionType)
    {
        const auto& ranked = problem_->rankedThroatsOfPore(poreDofIdx);

        if (ranked.empty())
            throw std::runtime_error("NO RANKED THROATS FOUND!");

        const Scalar bubbleRadius = sphericalRadius_(bubbleVolume);

        // 1) The bubble itself cannot be represented inside this pore body.
        if (bubbleRadius >= poreRadius_(fromThroatIdx, localDofIdx))
        {
            if (debugParticles_)
                std::cout << "[Throat " << fromThroatIdx << "] "
                        << "pore " << poreDofIdx << " is too small for bubble radius " << bubbleRadius << ".\n";

            dissolveCurrentBubble = true;
            dissolutionType = DestructiveEventType::DissolveTooBig;
            return std::nullopt;
        }

        // 2) Dissolve if the continuum solution says that the arrival pore contains non-wetting phase.
        Scalar nonWettingSaturation = 0.0;
        Scalar poreVolume = 0.0;
        std::tie(nonWettingSaturation, poreVolume) = getPoreGasInfo_(fromThroatIdx, localDofIdx);
        if (nonWettingSaturation > 0.0)
        {
            if (debugParticles_)
                std::cout << "[Throat " << fromThroatIdx << "] pore " << poreDofIdx
                         << " has non-wetting saturation " << nonWettingSaturation << ".\n";

            dissolveCurrentBubble = true;
            dissolutionType = DestructiveEventType::DissolveInvaded;
            return std::nullopt;
        }

        // 3) Dissolve if any neighboring throat is invaded.
        for (const auto throatIdxRaw : ranked)
        {
            const auto throatIdx = static_cast<std::size_t>(throatIdxRaw);

            if (isInvaded_(throatIdx))
            {
                if (debugParticles_)
                    std::cout << "[Throat " << fromThroatIdx << "] pore " << poreDofIdx
                        << ", neighboring throat " << throatIdx << " is invaded.\n";

                dissolveBubblesInThroat_(throatIdx);
                dissolveCurrentBubble = true;
                dissolutionType = DestructiveEventType::DissolveInvaded;
                return std::nullopt;
            }
        }

        // 4) Determine the preferred throat from the bubble velocity field.
        std::optional<NextThroatChoice> bestThroat;
        for (const auto throatIdxRaw : ranked)
        {
            const auto throatIdx = static_cast<std::size_t>(throatIdxRaw);

            const auto candidate = evaluateThroatChoice_(throatIdx, poreDofIdx, bubbleVolume);

            // Note: do NOT skip uAway <= 0 here.
            // If all candidate velocities point toward the pore, we still
            // want a deterministic preferred throat. The best one will then
            // fail canEnter and become the throat blocked by the stuck bubble.
            if (!bestThroat || candidate.uAway > bestThroat->uAway)
                bestThroat = candidate;
        }

        if (debugParticles_ && bestThroat)
        {
            std::cout << "[Pore " << poreDofIdx << "] preferred throat " << bestThroat->throatIdx
                << ": uAway=" << bestThroat->uAway
                << ", drivingPressure=" << bestThroat->drivingPressure << " Pa"
                << ", capillaryEntryPressure=" << bestThroat->capillaryEntryPressure << " Pa"
                << ", deformation=" << std::boolalpha << bestThroat->requiresDeformation
                << ", canEnter=" << bestThroat->canEnter << ".\n";
        }

        return bestThroat;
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

            predictDestructiveEvent_({
                DestructiveEventType::DissolveInvaded,
                particle.id(),
                invalidIndex_,
                c.throatIdx,
                c.localDofIdx
            });
            pd.remainingTime = 0.0;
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

            predictDestructiveEvent_({
                DestructiveEventType::DissolveInvaded,
                particle.id(),
                invalidIndex_,
                c.throatIdx,
                c.localDofIdx
            });
            pd.remainingTime = 0.0;
        }
    }

    void predictMergeEvents_()
    {
        struct MergeBubbleInfo
        {
            std::size_t bubbleId;
            Scalar halfBubbleLength;
        };

        struct PoreEndpointBubble
        {
            std::size_t bubbleId;
            std::size_t throatIdx;
            Scalar centerDistance;
            Scalar halfBubbleLength;
        };

        std::unordered_map<std::size_t, std::vector<MergeBubbleInfo>> byThroat;
        std::unordered_map<std::size_t, std::vector<PoreEndpointBubble>> byPore;

        // Organize detached bubbles by the throat they are in and by the pore endpoints of those throats.
        cloud_->forEachActiveParticle([&](const auto& particle)
        {
            const auto id = particle.id();
            const auto& pd = data_[id];

            if (!pd.detached || terminalEventPredictedFor_(id))
                return;

            const auto throatIdx = pd.elementIdx;
            const Scalar throatLength = poreToPoreDistance_(throatIdx);
            const Scalar halfBubbleLength = 0.5 * BubbleModel::length(sphericalRadius_(pd.volume), throatRadius_(throatIdx));

            byThroat[throatIdx].push_back({
                id,
                halfBubbleLength
            });

            byPore[problem_->poreDofIdxS0(throatIdx)].push_back({
                id,
                throatIdx,
                pd.s * throatLength,
                halfBubbleLength
            });

            byPore[problem_->poreDofIdxS1(throatIdx)].push_back({
                id,
                throatIdx,
                (1.0 - pd.s) * throatLength,
                halfBubbleLength
            });
        });

        // Check for merge events when bubbles share a throat
        for (auto& [throatIdx, bubbles] : byThroat)
        {
            std::sort(
                bubbles.begin(),
                bubbles.end(),
                [&](const auto& a, const auto& b)
                {
                    return data_[a.bubbleId].s < data_[b.bubbleId].s;
                }
            );

            const Scalar throatLength = poreToPoreDistance_(throatIdx);

            for (std::size_t edgeIdx = 0; edgeIdx + 1 < bubbles.size(); ++edgeIdx)
            {
                const auto& a = bubbles[edgeIdx];
                const auto& b = bubbles[edgeIdx + 1];
                if (a.bubbleId == b.bubbleId)
                    continue;

                const auto& pdA = data_[a.bubbleId];
                const auto& pdB = data_[b.bubbleId];
                const Scalar distance = std::abs(pdA.s - pdB.s) * throatLength;
                const bool crossed = pdA.initialS > pdB.initialS && pdA.initialElementIdx == pdB.initialElementIdx;
                const bool touching = distance <= a.halfBubbleLength + b.halfBubbleLength;

                if (touching || crossed)
                {
                    if (debugParticles_)
                        std::cout << "[MERGE PREDICT same-throat] bubbles " << a.bubbleId << " + " << b.bubbleId
                            << ", throat=" << throatIdx
                            << ", sA=" << pdA.s
                            << ", sB=" << pdB.s
                            << ", centerDistance=" << distance
                            << ", halfLengthSum=" << a.halfBubbleLength + b.halfBubbleLength
                            << ", touching=" << std::boolalpha << touching
                            << ", crossed=" << crossed << ".\n";

                    predictDestructiveEvent_({
                        DestructiveEventType::Merge,
                        std::min(a.bubbleId, b.bubbleId),
                        std::max(a.bubbleId, b.bubbleId),
                        throatIdx,
                        invalidIndex_,
                        throatIdx,
                        invalidIndex_
                    });
                }
            }
        }

        // Check for merge events when bubbles share a pore
        for (const auto& [poreIdx, endpointBubbles] : byPore)
        {
            for (std::size_t first = 0; first < endpointBubbles.size(); ++first)
            {
                for (std::size_t second = first + 1; second < endpointBubbles.size(); ++second)
                {
                    const auto& a = endpointBubbles[first];
                    const auto& b = endpointBubbles[second];
                    if (a.bubbleId == b.bubbleId || a.throatIdx == b.throatIdx)
                        continue;

                    const bool touching = a.centerDistance + b.centerDistance <= a.halfBubbleLength + b.halfBubbleLength;
                    if (!touching)
                        continue;

                    if (debugParticles_)
                        std::cout << "[MERGE PREDICT cross-throat] bubbles " << a.bubbleId << " + " << b.bubbleId
                            << ", pore=" << poreIdx
                            << ", throats=" << a.throatIdx << " + " << b.throatIdx
                            << ", distanceA=" << a.centerDistance
                            << ", distanceB=" << b.centerDistance
                            << ", distanceSum=" << a.centerDistance + b.centerDistance
                            << ", halfLengthSum=" << a.halfBubbleLength + b.halfBubbleLength << ".\n";

                    const bool aFirst = a.bubbleId < b.bubbleId;
                    predictDestructiveEvent_({
                        DestructiveEventType::Merge,
                        aFirst ? a.bubbleId : b.bubbleId,
                        aFirst ? b.bubbleId : a.bubbleId,
                        aFirst ? a.throatIdx : b.throatIdx,
                        invalidIndex_,
                        aFirst ? b.throatIdx : a.throatIdx,
                        poreIdx
                    });
                }
            }
        }
    }

    bool predictDissolveTooBigIfNeeded_(
    std::size_t bubbleId,
    ParticleData& pd)
    {
        if (pd.volume <= 0.0)
            return false;

        const auto throatIdx = pd.elementIdx;
        const auto localDofIdx = pd.s < 0.5 ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);

        const Scalar bubbleRadius = sphericalRadius_(pd.volume);
        const Scalar poreRadius = poreRadius_(throatIdx, localDofIdx);
        const Scalar bubbleLength = BubbleModel::length(bubbleRadius, throatRadius_(throatIdx));
        const Scalar poreToPoreDistance = poreToPoreDistance_(throatIdx);

        const bool tooBigForPore = bubbleRadius >= poreRadius;
        const bool tooLongForRepresentation = bubbleLength >= poreToPoreDistance;

        if (!tooBigForPore && !tooLongForRepresentation)
            return false;

        if (debugParticles_)
        {
            std::cout << "[Throat " << throatIdx << "] Bubble " << bubbleId
                << " is too large for its current representation."
                << " bubbleRadius=" << bubbleRadius
                << ", poreRadius=" << poreRadius
                << ", bubbleLength=" << bubbleLength
                << ", poreToPoreDistance=" << poreToPoreDistance
                << ", tooBigForPore=" << std::boolalpha << tooBigForPore
                << ", tooLong=" << tooLongForRepresentation
                << ". Predicting DissolveTooBig.\n";
        }

        predictDestructiveEvent_({
            DestructiveEventType::DissolveTooBig,
            bubbleId,
            invalidIndex_,
            throatIdx,
            localDofIdx
        });

        pd.remainingTime = 0.0;
        pd.velocity = 0.0;

        return true;
    }

    void applySelectedMergeEvents_()
    {
        std::unordered_map<std::size_t, std::vector<std::size_t>> byThroat;
        cloud_->forEachActiveParticle([&](const auto& particle)
        {
            const auto id = particle.id();
            const auto& pd = data_[particle.id()];
            if (pd.detached && !terminalEventPredictedFor_(id))
                byThroat[pd.elementIdx].push_back(id);
        });

        for (auto& [throatIdx, ids] : byThroat)
        {
            std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b)
            {
                return data_[a].s < data_[b].s;
            });
            if (ids.size() < 2)
                continue;

            // edges are defined between consecutive particles in the sorted list
            std::vector<bool> selectedEdges(ids.size() - 1, false);
            std::vector<DestructiveEvent> edgeEvents(ids.size() - 1);
            for (std::size_t edgeIdx = 0; edgeIdx + 1 < ids.size(); ++edgeIdx)
            {
                const auto idA = ids[edgeIdx];
                const auto idB = ids[edgeIdx + 1];
                edgeEvents[edgeIdx] = {
                    DestructiveEventType::Merge,
                    std::min(idA, idB),
                    std::max(idA, idB),
                    throatIdx,
                    invalidIndex_,
                    throatIdx,
                    invalidIndex_
                };
                selectedEdges[edgeIdx] = destructiveEventPredicted_(edgeEvents[edgeIdx])
                    && std::binary_search(
                        selectedDestructiveEvents_.begin(),
                        selectedDestructiveEvents_.end(),
                        edgeEvents[edgeIdx]
                    );
            }

            std::size_t componentBegin = 0;
            while (componentBegin + 1 < ids.size())
            {
                if (!selectedEdges[componentBegin])
                {
                    ++componentBegin;
                    continue;
                }

                std::size_t componentEnd = componentBegin + 1;
                while (componentEnd < selectedEdges.size() && selectedEdges[componentEnd])
                    ++componentEnd;

                std::size_t keepId = ids[componentBegin];
                Scalar totalVolume = 0.0;
                Scalar volumeWeightedS = 0.0;
                Scalar volumeWeightedRemainingTime = 0.0;
                Scalar volumeInS0 = 0.0;
                Scalar volumeInS1 = 0.0;
                std::unordered_map<std::size_t, Particle*> particlesById;

                cloud_->forEachActiveParticle([&](auto& particle)
                {
                    if (std::find(ids.begin() + componentBegin,
                                ids.begin() + componentEnd + 1,
                                particle.id())
                                != ids.begin() + componentEnd + 1)
                        particlesById[particle.id()] = &particle;
                });

                std::size_t stuckAnchorId = invalidIndex_;
                bool componentHasStuckBubble = false;
                Scalar stuckS = 0.0;
                for (std::size_t idx = componentBegin; idx <= componentEnd; ++idx)
                {
                    const auto id = ids[idx];
                    const auto& pd = data_[id];

                    if (pd.volume > data_[keepId].volume
                        || (pd.volume == data_[keepId].volume && id < keepId))
                        keepId = id;

                    totalVolume += pd.volume;
                    volumeWeightedS += pd.volume * pd.s;
                    volumeWeightedRemainingTime += pd.volume * pd.remainingTime;
                    (pd.s < 0.5 ? volumeInS0 : volumeInS1) += pd.volume;

                    if (pd.stuck)
                    {
                        if (!componentHasStuckBubble)
                        {
                            componentHasStuckBubble = true;
                            stuckS = pd.s;
                            stuckAnchorId = id;
                        }
                        else
                        {
                            if (std::abs(pd.s - stuckS) > 1e-12)
                                DUNE_THROW(Dune::InvalidStateException,"Merge component contains stuck bubbles at different throat entrances");

                            const auto& anchorPd = data_[stuckAnchorId];
                            if (pd.volume > anchorPd.volume || (pd.volume == anchorPd.volume && id < stuckAnchorId))
                                stuckAnchorId = id;
                        }
                    }
                }

                if (componentHasStuckBubble)
                    keepId = stuckAnchorId;

                const Scalar mergedS = componentHasStuckBubble ? stuckS : volumeWeightedS / totalVolume;
                auto& keepPd = data_[keepId];
                keepPd.s = mergedS;
                keepPd.volume = totalVolume;
                keepPd.stuck = componentHasStuckBubble;

                if (keepPd.stuck)
                {
                    keepPd.remainingTime = 0.0;
                    keepPd.velocity = 0.0;
                }
                else
                {
                    keepPd.remainingTime = volumeWeightedRemainingTime / totalVolume;
                    keepPd.velocity = bubbleVelocityModel_(throatIdx, totalVolume);
                }

                const auto localDofIdxS0 = problem_->localDofIdxS0(throatIdx);
                const auto localDofIdxS1 = problem_->localDofIdxS1(throatIdx);
                const bool finalIsS0 = mergedS < 0.5;
                const Scalar movedVolume = finalIsS0 ? volumeInS1 : volumeInS0;
                if (movedVolume > 0.0)
                    problem_->moveBubbleVolume(
                        throatIdx,
                        finalIsS0 ? localDofIdxS1 : localDofIdxS0,
                        finalIsS0 ? localDofIdxS0 : localDofIdxS1,
                        movedVolume
                    );

                if (const auto it = particlesById.find(keepId); it != particlesById.end())
                    updateGlobalBubblePosition_(*it->second, keepPd);

                for (std::size_t idx = componentBegin; idx <= componentEnd; ++idx)
                {
                    const auto id = ids[idx];
                    mergedSurvivorByBubbleId_[id] = keepId;
                    if (id == keepId)
                        continue;
                    if (const auto it = particlesById.find(id); it != particlesById.end())
                        cloud_->deactivateParticle(*it->second);
                    data_[id].remainingTime = 0.0;
                    data_[id].velocity = 0.0;
                    data_[id].volume = 0.0;
                    data_[id].detached = false;
                    data_[id].stuck = false;
                }

                bubbleCounters_.merged += componentEnd - componentBegin;
                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Merged,
                    keepId,
                    totalVolume,
                    invalidIndex_,
                    invalidIndex_,
                    throatIdx,
                    throatIdx
                );
                for (std::size_t edgeIdx = componentBegin; edgeIdx < componentEnd; ++edgeIdx)
                    resolvedDestructiveEvents_.push_back(edgeEvents[edgeIdx]);

                predictDissolveTooBigIfNeeded_(keepId, keepPd);
                componentBegin = componentEnd + 1;
            }
        }

        // Cross-throat merge events are applied at their shared pore after all
        // same-throat merge components have been resolved.
        for (const auto& selectedEvent : selectedDestructiveEvents_)
        {
            if (selectedEvent.type != DestructiveEventType::Merge
                || selectedEvent.sharedPoreIdx == invalidIndex_
                || !destructiveEventPredicted_(selectedEvent))
                continue;

            const auto firstId = mergedSurvivor_(selectedEvent.bubbleId);
            const auto secondId = mergedSurvivor_(selectedEvent.otherBubbleId);
            if (firstId == secondId)
            {
                continue;
            }

            Particle* firstParticle = nullptr;
            Particle* secondParticle = nullptr;
            cloud_->forEachActiveParticle([&](auto& particle)
            {
                if (particle.id() == firstId)
                    firstParticle = &particle;
                else if (particle.id() == secondId)
                    secondParticle = &particle;
            });

            if (!firstParticle || !secondParticle)
                continue;

            // Every event handled here belongs to the contact graph predicted
            // before any merge was applied. Resolve all edges in that graph as
            // one logical component. Contacts created by these merges were not
            // predicted and therefore wait for the next outer iteration.
            if (data_[firstId].elementIdx == data_[secondId].elementIdx)
            {
                auto& firstData = data_[firstId];
                auto& secondData = data_[secondId];

                const auto throatIdx = firstData.elementIdx;

                // Prefer to keep the bubble which is stuck. If not choose the bigger bubble.
                bool keepFirst;
                if (firstData.stuck != secondData.stuck)
                    keepFirst = firstData.stuck;
                else                    
                    keepFirst = firstData.volume > secondData.volume
                        || (firstData.volume == secondData.volume && firstId < secondId);

                const auto keepId = keepFirst ? firstId : secondId;
                const auto killId = keepFirst ? secondId : firstId;

                auto* keepParticle = keepFirst ? firstParticle : secondParticle;
                auto* killParticle = keepFirst ? secondParticle : firstParticle;

                auto& keepData = data_[keepId];
                auto& killData = data_[killId];

                const bool firstStuck = firstData.stuck;
                const bool secondStuck = secondData.stuck;
                const bool mergedStuck = firstStuck || secondStuck;

                const Scalar keepVolume = keepData.volume;
                const Scalar killVolume = killData.volume;
                const Scalar totalVolume = keepVolume + killVolume;

                Scalar mergedS;

                if (firstStuck && secondStuck)
                {
                    if (std::abs(firstData.s - secondData.s) > 1e-12)
                        DUNE_THROW(Dune::InvalidStateException, "Cannot merge stuck bubbles located at opposite throat entrances");

                    mergedS = firstData.s;
                }
                else if (firstStuck)
                    mergedS = firstData.s;
                else if (secondStuck)
                    mergedS = secondData.s;
                else
                    mergedS = (firstData.volume * firstData.s + secondData.volume * secondData.s) / totalVolume;

                const Scalar mergedRemainingTime =
                    (keepVolume * keepData.remainingTime
                + killVolume * killData.remainingTime)
                    / totalVolume;

                const auto oldKeepLocalDofIdx =
                    keepData.s < 0.5
                    ? problem_->localDofIdxS0(throatIdx)
                    : problem_->localDofIdxS1(throatIdx);

                const auto oldKillLocalDofIdx =
                    killData.s < 0.5
                    ? problem_->localDofIdxS0(throatIdx)
                    : problem_->localDofIdxS1(throatIdx);

                const auto newLocalDofIdx =
                    mergedS < 0.5
                    ? problem_->localDofIdxS0(throatIdx)
                    : problem_->localDofIdxS1(throatIdx);

                // Move each old contribution if necessary so all merged volume
                // is stored in the SCV containing the final merged center.
                if (oldKeepLocalDofIdx != newLocalDofIdx)
                    problem_->moveBubbleVolume(
                        throatIdx,
                        oldKeepLocalDofIdx,
                        newLocalDofIdx,
                        keepVolume
                    );

                if (oldKillLocalDofIdx != newLocalDofIdx)
                    problem_->moveBubbleVolume(
                        throatIdx,
                        oldKillLocalDofIdx,
                        newLocalDofIdx,
                        killVolume
                    );

                keepData.s = mergedS;
                keepData.volume = totalVolume;
                keepData.detached = true;
                keepData.stuck = mergedStuck;

                if (mergedStuck)
                {
                    keepData.remainingTime = 0.0;
                    keepData.velocity = 0.0;
                }
                else
                {
                    keepData.remainingTime = mergedRemainingTime;
                    keepData.velocity = bubbleVelocityModel_(throatIdx, totalVolume);
                }

                updateGlobalBubblePosition_(*keepParticle, keepData);

                cloud_->deactivateParticle(*killParticle);
                killData.remainingTime = 0.0;
                killData.velocity = 0.0;
                killData.volume = 0.0;
                killData.detached = false;
                killData.stuck = false;

                mergedSurvivorByBubbleId_[firstId] = keepId;
                mergedSurvivorByBubbleId_[secondId] = keepId;
                mergedSurvivorByBubbleId_[selectedEvent.bubbleId] = keepId;
                mergedSurvivorByBubbleId_[selectedEvent.otherBubbleId] = keepId;

                bubbleCounters_.merged++;

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Merged,
                    keepId,
                    totalVolume,
                    invalidIndex_,
                    invalidIndex_,
                    throatIdx,
                    throatIdx
                );

                resolvedDestructiveEvents_.push_back(selectedEvent);
                predictDissolveTooBigIfNeeded_(keepId, keepData);
                continue;
            }


            auto& firstData = data_[firstId];
            auto& secondData = data_[secondId];

            const bool firstStuck = firstData.stuck;
            const bool secondStuck = secondData.stuck;
            const bool mergedStuck = firstStuck || secondStuck;

            bool keepFirst;

            if (firstStuck != secondStuck)
            {
                // The already-stuck bubble anchors the merge.
                keepFirst = firstStuck;
            }
            else
            {
                keepFirst = firstData.volume > secondData.volume
                    || (firstData.volume == secondData.volume
                        && firstId < secondId);
            }

            const auto keepId = keepFirst ? firstId : secondId;
            const auto killId = keepFirst ? secondId : firstId;
            auto* keepParticle = keepFirst ? firstParticle : secondParticle;
            auto* killParticle = keepFirst ? secondParticle : firstParticle;
            auto& keepData = data_[keepId];
            auto& killData = data_[killId];

            const auto keepThroatIdx = keepData.elementIdx;
            const auto killThroatIdx = killData.elementIdx;
            std::size_t killSharedPoreLocalDofIdx = invalidIndex_;
            if (problem_->poreDofIdxS0(killThroatIdx) == selectedEvent.sharedPoreIdx)
                killSharedPoreLocalDofIdx = problem_->localDofIdxS0(killThroatIdx);
            else if (problem_->poreDofIdxS1(killThroatIdx) == selectedEvent.sharedPoreIdx)
                killSharedPoreLocalDofIdx = problem_->localDofIdxS1(killThroatIdx);
            else
                continue;

            // For a merge across a pore, retain the already-stuck bubble's
            // throat if one exists; otherwise retain the larger bubble's throat.
            Scalar mergedS = 0.0;
            std::size_t keepLocalDofIdx = invalidIndex_;
            if (problem_->poreDofIdxS0(keepThroatIdx) == selectedEvent.sharedPoreIdx)
            {
                mergedS = 0.0;
                keepLocalDofIdx = problem_->localDofIdxS0(keepThroatIdx);
            }
            else if (problem_->poreDofIdxS1(keepThroatIdx) == selectedEvent.sharedPoreIdx)
            {
                mergedS = 1.0;
                keepLocalDofIdx = problem_->localDofIdxS1(keepThroatIdx);
            }
            else
                continue;

            const auto oldKeepLocalDofIdx = keepData.s < 0.5 ? problem_->localDofIdxS0(keepThroatIdx) : problem_->localDofIdxS1(keepThroatIdx);
            const auto oldKillLocalDofIdx = killData.s < 0.5 ? problem_->localDofIdxS0(killThroatIdx) : problem_->localDofIdxS1(killThroatIdx);

            const Scalar keepVolume = keepData.volume;
            const Scalar killVolume = killData.volume;
            const Scalar totalVolume = keepVolume + killVolume;
            const Scalar mergedRemainingTime = (keepVolume * keepData.remainingTime + killVolume * killData.remainingTime) / totalVolume;

            if (oldKeepLocalDofIdx != keepLocalDofIdx)
                problem_->moveBubbleVolume(
                    keepThroatIdx,
                    oldKeepLocalDofIdx,
                    keepLocalDofIdx,
                    keepVolume
                );

            // Move the absorbed bubble to the shared pore in its source throat
            // before transferring it. This preserves its along-throat
            // bubble counterflux.
            if (oldKillLocalDofIdx != killSharedPoreLocalDofIdx)
                problem_->moveBubbleVolume(
                    killThroatIdx,
                    oldKillLocalDofIdx,
                    killSharedPoreLocalDofIdx,
                    killVolume
                );

            // The representation transfer happens at one pore and therefore
            // adds no further along-throat counterflux.
            problem_->removeBubbleVolume(killThroatIdx, killSharedPoreLocalDofIdx, killVolume);
            problem_->addBubbleVolume(keepThroatIdx, keepLocalDofIdx, killVolume);

            keepData.s = mergedS;
            keepData.volume = totalVolume;
            keepData.detached = true;
            keepData.stuck = mergedStuck;

            if (mergedStuck)
            {
                keepData.remainingTime = 0.0;
                keepData.velocity = 0.0;
            }
            else
            {
                keepData.remainingTime = mergedRemainingTime;
                keepData.velocity = bubbleVelocityModel_(keepThroatIdx, totalVolume);
            }
            updateGlobalBubblePosition_(*keepParticle, keepData);

            cloud_->deactivateParticle(*killParticle);
            killData.remainingTime = 0.0;
            killData.velocity = 0.0;
            killData.volume = 0.0;
            killData.detached = false;
            killData.stuck = false;

            mergedSurvivorByBubbleId_[firstId] = keepId;
            mergedSurvivorByBubbleId_[secondId] = keepId;
            mergedSurvivorByBubbleId_[selectedEvent.bubbleId] = keepId;
            mergedSurvivorByBubbleId_[selectedEvent.otherBubbleId] = keepId;

            bubbleCounters_.merged++;
            emitBubblePoreEvent_(
                BubblePoreEvent::Type::Merged,
                keepId,
                totalVolume,
                selectedEvent.sharedPoreIdx,
                selectedEvent.sharedPoreIdx,
                killThroatIdx,
                keepThroatIdx
            );
            resolvedDestructiveEvents_.push_back(selectedEvent);

            predictDissolveTooBigIfNeeded_(keepId, keepData);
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
            if (!pd.stuck)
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
    ThroatPressureDropCallback getThroatPressureDrop_;
    bool doActivateParticlesAtInlet_ = true;
    bool randomSource_, singleInjection_;
    std::unordered_set<std::size_t> spawnedInletPores_;
    bool useBuoyancy_, useAdvection_, particleLogging_;
    bool debugParticles_ = false;
    bool debugParticlesInjection_ = false;
    std::vector<Scalar> throatRadiusCached_;
    std::vector<std::array<Scalar, 2>> poreRadiusCached_;
    Scalar fixedBubbleVelocity_, fixedBubbleSize_;
    Scalar injectionProbability_;
    Scalar muL_, muG_, rhoL_, rhoG_, drho_, surfaceTension_;
    Scalar oxygenFlux_, clSurfaceArea_, sourceDensity_, reactionRatio_, detachmentRadius_, detachmentVolume_;
    Scalar fullDt_ = 0.0;
    mutable std::mt19937 rndGen_;
    BubbleCounters bubbleCounters_;
    DestructiveEvents selectedDestructiveEvents_;
    DestructiveEvents predictedDestructiveEvents_;
    DestructiveEvents resolvedDestructiveEvents_;
    std::unordered_map<std::size_t, std::size_t> mergedSurvivorByBubbleId_;
};

} // end namespace Dumux

#endif