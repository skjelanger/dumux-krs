// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.
//
/*!
 * \file
 * \brief Discrete-bubble tracker for the coupled pore-network model.
 *
 * \details Advances bubbles through pores and throats and handles growth,
 * detachment, merging, dissolution, trapping, and exit events. It also
 * supplies the bubble state and hydraulic corrections used by the continuum
 * flow solve and supports checkpointing during coupling iterations.
 */
#ifndef DUMUX_HYBRID_PNM_PARTICLES_HH_KRS
#define DUMUX_HYBRID_PNM_PARTICLES_HH_KRS

#include <algorithm>
#include <iomanip>
#include <random>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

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

public:
    enum class DissolutionReason
    {
        None,
        Invaded,
        Stuck,
        TooBig,
        TooLong
    };

private:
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
        bool dissolving = false;
        DissolutionReason dissolutionReason = DissolutionReason::None;
    };

    struct BubbleCounters
    {
        std::size_t created = 0;
        std::size_t multipleThroatJumps = 0;
        std::size_t merged = 0;
        std::size_t dissolvedInvaded = 0;
        std::size_t dissolvedStuck = 0;
        std::size_t stuck = 0;
        std::size_t dissolvedTooBig = 0;
        std::size_t predictedDissolveTooLong = 0;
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
        Scalar fullDt = 0.0;
    };

    struct CloudCompareResult
    {
        bool sameActiveParticles = true;
        bool sameThroats = true;
        bool sameDetachedState = true;
        bool sameStuckState = true;
        bool sameDissolvingState = true;
        bool sameBubbleVolumes = true;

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
        Dissolve,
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
        DissolutionReason dissolutionReason = DissolutionReason::None;

        auto physicalEventKey() const
        {
            // Keep the originating overlong event distinct from ordinary
            // dissolution; its remainder may later fit and use one pore.
            if (type == DestructiveEventType::Dissolve)
                return std::tuple{
                    type,
                    bubbleId,
                    invalidIndex_,
                    throatIdx,
                    localDofIdx,
                    invalidIndex_,
                    invalidIndex_,
                    dissolutionReason == DissolutionReason::TooLong
                };

            return std::tuple{
                type,
                bubbleId,
                otherBubbleId,
                throatIdx,
                localDofIdx,
                otherThroatIdx,
                sharedPoreIdx,
                false
            };
        }

        bool operator==(const DestructiveEvent& other) const
        {
            return physicalEventKey() == other.physicalEventKey();
        }

        bool operator<(const DestructiveEvent& other) const
        {
            return physicalEventKey() < other.physicalEventKey();
        }
    };

    using DestructiveEvents = std::vector<DestructiveEvent>;

    static const char* destructiveEventName(DestructiveEventType type)
    {
        switch (type)
        {
            case DestructiveEventType::Dissolve: return "dissolve";
            case DestructiveEventType::Exit: return "exit";
            case DestructiveEventType::Merge: return "merge";
            case DestructiveEventType::Stuck: return "stuck";
        }
        return "unknown";
    }

    static const char* dissolutionReasonName(DissolutionReason reason)
    {
        switch (reason)
        {
            case DissolutionReason::None: return "none";
            case DissolutionReason::Invaded: return "invaded";
            case DissolutionReason::Stuck: return "stuck";
            case DissolutionReason::TooBig: return "too-big";
            case DissolutionReason::TooLong: return "too-long";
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
        singleInjection_ = getParam<bool>("Particles.SingleInjection");
        dissolveStuckBubbles_ = getParam<bool>("Particles.DissolveStuckBubbles");

        useBuoyancy_ = getParam<bool>("BubbleVelocityModel.UseBuoyancy");
        useAdvection_ = getParam<bool>("BubbleVelocityModel.UseAdvection");
        fixedBubbleVelocity_ = getParam<Scalar>("BubbleVelocityModel.FixedVelocity");
        
        particleLogging_ = getParam<bool>("Output.ParticleLogging");
        debugParticles_ = getParam<bool>("Output.DebugParticles");
        debugDissolution_ = getParam<bool>("Output.DebugDissolution", debugParticles_);
        dissolutionSaturationLimit_ = getParam<Scalar>("Particles.DissolutionSaturationLimit");
        if (!(dissolutionSaturationLimit_ > 0.0 && dissolutionSaturationLimit_ < 1.0))
            DUNE_THROW(Dune::InvalidStateException, "Particles.DissolutionSaturationLimit must be in (0, 1)");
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
        std::cout << "Dissolve stuck bubbles: " << std::boolalpha << dissolveStuckBubbles_ << ".\n";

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
        dissolutionDiagnosticPores_.clear();
        dissolutionDiagnostics_.clear();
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
    void setGetAcceptedPoreGasInfoCallback(PoreGasInfoCallback cb) { getAcceptedPoreGasInfo_ = std::move(cb); }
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

        for (const auto& inlet : problem_->inletPores())
        {
            Scalar sn=0.0, Vp=0.0;
            std::tie(sn, Vp) = getPoreGasInfo_(inlet.throatIdx, inlet.localDofIdx);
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
    const std::vector<std::size_t>& dissolutionDiagnosticPores() const { return dissolutionDiagnosticPores_; }

    // Replays replace this buffer; only the accepted timestep is printed.
    void printDissolutionDiagnostics(Scalar time) const
    {
        if (dissolutionDiagnostics_.empty())
            return;

        std::ostringstream output;
        output << std::setprecision(6);
        for (const auto& diagnostic : dissolutionDiagnostics_)
            output << "[Dissolution] time=" << time << " " << diagnostic << '\n';
        std::cout << output.str() << std::flush;
    }

    std::vector<std::size_t> bubbleCountInPoreBodies(std::size_t numDofs) const // function used for logging
    {
        std::vector<std::size_t> counts(numDofs, 0);

        cloud_->forEachActiveParticle([&](const auto& p)
        {
            const auto& pd = data_[p.id()];
            const auto poreDofIdx = pd.s < 0.5 ? problem_->poreDofIdxS0(pd.elementIdx) : problem_->poreDofIdxS1(pd.elementIdx);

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
            Dissolving,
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

            if (pdA.dissolving != pdB.dissolving
                || (pdA.dissolving && pdB.dissolving
                    && (pdA.dissolutionReason == DissolutionReason::TooLong)
                        != (pdB.dissolutionReason == DissolutionReason::TooLong)))
                result.sameDissolvingState = false;

            const Scalar volumeScale = std::max(std::abs(pdA.volume), std::abs(pdB.volume));
            if (std::abs(pdA.volume - pdB.volume) > 1e-10*volumeScale)
                result.sameBubbleVolumes = false;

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
        // Preserve the first diagnostic reason when equivalent dissolution
        // events were predicted for the same bubble and location.
        std::stable_sort(events.begin(), events.end());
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
        return type == DestructiveEventType::Dissolve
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
                const auto sharedPoreIdx = selectedEvent.sharedPoreIdx;

                if (sharedPoreIdx == invalidIndex_)
                    DUNE_THROW(Dune::InvalidStateException, "Stuck event is missing shared pore");

                // The bubble must still be sitting at the endpoint where the Stuck event was predicted.
                if (localDofIdx != selectedEvent.localDofIdx)
                {
                    if (debugParticles_)
                        std::cout << "[Destructive event] Bubble " << survivorId
                            << " is not at the expected local dof " << selectedEvent.localDofIdx
                            << ". Skipping Stuck event.\n";
                    continue;
                }

                const auto actualPoreIdx = poreDofIdx_(pd.elementIdx, localDofIdx);

                if (actualPoreIdx != sharedPoreIdx)
                    DUNE_THROW(Dune::InvalidStateException, "Stuck bubble endpoint does not match shared pore");

                // Keep the bubble represented on the throat it arrived through.
                // Do not move bubble volume to a preferred outgoing throat.
                pd.velocity = 0.0;
                pd.remainingTime = 0.0;
                pd.detached = true;
                pd.stuck = true;

                updateGlobalBubblePosition_(*particle, pd);

                ++bubbleCounters_.stuck;

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Stuck,
                    *particle,
                    pd,
                    sharedPoreIdx,
                    sharedPoreIdx,
                    pd.elementIdx,
                    pd.elementIdx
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
            else if (selectedEvent.type == DestructiveEventType::Dissolve)
            {
                if (!getAcceptedPoreGasInfo_)
                    DUNE_THROW(Dune::InvalidStateException, "Dissolution requires accepted pore gas information");

                // Use the accepted beginning-of-step saturation, not the changing Newton iterate.
                // Reserve capacity for all previously queued gas,
                // including other bubbles dissolved into this same pore.
                const auto poreDofIdx = poreDofIdx_(pd.elementIdx, localDofIdx);
                const auto [acceptedSn, poreVolume] = getAcceptedPoreGasInfo_(pd.elementIdx, localDofIdx);
                const Scalar queuedGasMass = problem_->poreMassSourceSummary(poreDofIdx).gasMassSource;

                // Leave a small wetting fraction
                const Scalar capacity = std::max(Scalar(0.0), (dissolutionSaturationLimit_ - std::clamp(acceptedSn, Scalar(0.0), Scalar(1.0)))*poreVolume - queuedGasMass/rhoG_);
                const Scalar originalVolume = pd.volume;

                if (!pd.dissolving)
                    pd.dissolutionReason = selectedEvent.dissolutionReason;
                const bool splitBetweenPores = pd.dissolutionReason == DissolutionReason::TooLong
                    && originalVolume > 0.0
                    && BubbleModel::length(sphericalRadius_(originalVolume), throatRadius_(pd.elementIdx)) >= poreToPoreDistance_(pd.elementIdx);
                const auto otherLocalDofIdx = localDofIdx == problem_->localDofIdxS0(pd.elementIdx)
                    ? problem_->localDofIdxS1(pd.elementIdx) : problem_->localDofIdxS0(pd.elementIdx);
                Scalar otherCapacity = 0.0;
                if (splitBetweenPores)
                {
                    const auto [otherSn, otherPoreVolume] = getAcceptedPoreGasInfo_(pd.elementIdx, otherLocalDofIdx);
                    const auto otherPoreIdx = poreDofIdx_(pd.elementIdx, otherLocalDofIdx);
                    const Scalar otherQueuedGasMass = problem_->poreMassSourceSummary(otherPoreIdx).gasMassSource;
                    otherCapacity = std::max(Scalar(0.0),
                        (dissolutionSaturationLimit_ - std::clamp(otherSn, Scalar(0.0), Scalar(1.0)))*otherPoreVolume
                        - otherQueuedGasMass/rhoG_);
                }
                
                // Keep the conversion exactly balanced, including when either pore has insufficient capacity. 
                const Scalar dissolvedHere = splitBetweenPores
                    ? std::min({Scalar(0.5)*originalVolume, capacity, otherCapacity})
                    : std::min(originalVolume, capacity);
                const Scalar dissolvedOther = splitBetweenPores ? dissolvedHere : Scalar(0.0);
                const Scalar dissolvedVolume = dissolvedHere + dissolvedOther;
                pd.remainingTime = 0.0;
                pd.velocity = 0.0;

                if (dissolvedVolume > 0.0)
                {
                    problem_->addGasMass(pd.elementIdx, localDofIdx, dissolvedHere*rhoG_);
                    problem_->removeBubbleVolume(pd.elementIdx, localDofIdx, dissolvedHere);
                    if (dissolvedOther > 0.0)
                    {
                        // Only the share crossing the throat displaces water.
                        // Move it before replacing its discrete volume by gas.
                        problem_->moveBubbleVolume(pd.elementIdx, localDofIdx, otherLocalDofIdx, dissolvedOther);
                        problem_->addGasMass(pd.elementIdx, otherLocalDofIdx, dissolvedOther*rhoG_);
                        problem_->removeBubbleVolume(pd.elementIdx, otherLocalDofIdx, dissolvedOther);
                    }
                    problem_->gasStats().dissolvedBubbleGasMass += dissolvedVolume*rhoG_;
                }
                pd.volume = originalVolume - dissolvedVolume;
                pd.dissolving = pd.volume > 0.0;

                if (debugDissolution_)
                {
                    std::ostringstream diagnostic;
                    diagnostic << std::setprecision(6)
                        << "bubble=" << survivorId << " pore=" << poreDofIdx
                        << " reason=" << dissolutionReasonName(pd.dissolutionReason)
                        << " dt=" << problem_->currentDt()
                        << " bubbleVolume=" << originalVolume << " poreVolume=" << poreVolume
                        << " acceptedSn=" << acceptedSn << " queuedGasVolume=" << queuedGasMass/rhoG_
                        << " capacity=" << capacity << " dissolvedVolume=" << dissolvedVolume
                        << " remainingBubbleVolume=" << pd.volume;
                    if (pd.dissolutionReason == DissolutionReason::TooLong)
                        diagnostic << " splitBetweenPores=" << splitBetweenPores;
                    if (splitBetweenPores)
                        diagnostic << " otherPore=" << poreDofIdx_(pd.elementIdx, otherLocalDofIdx)
                            << " otherCapacity=" << otherCapacity
                            << " dissolvedHere=" << dissolvedHere << " dissolvedOther=" << dissolvedOther;
                    dissolutionDiagnostics_.push_back(diagnostic.str());
                    if (std::find(dissolutionDiagnosticPores_.begin(), dissolutionDiagnosticPores_.end(), poreDofIdx)
                        == dissolutionDiagnosticPores_.end())
                        dissolutionDiagnosticPores_.push_back(poreDofIdx);
                    if (splitBetweenPores)
                    {
                        const auto otherPoreIdx = poreDofIdx_(pd.elementIdx, otherLocalDofIdx);
                        if (std::find(dissolutionDiagnosticPores_.begin(), dissolutionDiagnosticPores_.end(), otherPoreIdx)
                            == dissolutionDiagnosticPores_.end())
                            dissolutionDiagnosticPores_.push_back(otherPoreIdx);
                    }
                }

                // Log the mass actually converted this step. A partial conversion
                // leaves an active stationary particle with its remaining volume.
                emitBubblePoreEvent_(pd.dissolving ? BubblePoreEvent::Type::Dissolving : BubblePoreEvent::Type::Dissolved,
                    survivorId, dissolvedHere, poreDofIdx, poreDofIdx, pd.elementIdx, invalidIndex_
                );
                if (dissolvedOther > 0.0)
                    emitBubblePoreEvent_(pd.dissolving ? BubblePoreEvent::Type::Dissolving : BubblePoreEvent::Type::Dissolved,
                        survivorId, dissolvedOther, poreDofIdx, poreDofIdx_(pd.elementIdx, otherLocalDofIdx), pd.elementIdx, invalidIndex_
                    );

                if (pd.dissolving)
                {
                    handledSurvivors.insert(survivorId);
                    resolvedDestructiveEvents_.push_back(selectedEvent);
                    continue;
                }

                // Count a dissolved bubble only once, when its last gas is converted.
                switch (pd.dissolutionReason)
                {
                    case DissolutionReason::TooBig:
                    case DissolutionReason::TooLong:
                        bubbleCounters_.dissolvedTooBig++;
                        break;
                    case DissolutionReason::Stuck:
                        bubbleCounters_.dissolvedStuck++;
                        break;
                    case DissolutionReason::Invaded:
                        bubbleCounters_.dissolvedInvaded++;
                        break;
                    case DissolutionReason::None:
                        DUNE_THROW(Dune::InvalidStateException, "Dissolve event is missing a dissolution reason");
                }
            }
            else
                throw std::runtime_error("UNHANDLED DESTRUCTIVE EVENT TYPE!");

            deactivateParticle_(*particle, pd);

            handledSurvivors.insert(survivorId);
            resolvedDestructiveEvents_.push_back(selectedEvent);
        }
    }

    // spawn particles at the inlet during the current dt step
    void activateParticlesAtInlet(const Scalar dt)
    {
        if (problem_->inletPores().empty())
            throw std::runtime_error("NO INLET PORES FOUND!");

        // main injection loop
        for (const auto& inlet : problem_->inletPores())
        {
            const auto throatIdx = inlet.throatIdx;
            const auto localDofIdx = inlet.localDofIdx;

            Scalar sn = 0.0, Vp = 0.0, growthTime = dt;
            std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdx);
            const Scalar poreRadius = poreRadius_(throatIdx, localDofIdx);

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
                            << ", detachment radius bigger than pore=" << (detachmentRadius_ >= poreRadius)
                            << ". Dissolving source directly.\n";

                    problem_->addGasMass(throatIdx, localDofIdx, gasSourceMass);
                    problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                    problem_->gasStats().continuumGasMassAdded += gasSourceMass;

                    // dissolve bubbles in the invaded throat or invaded source pore.
                    if (inletThroatInvaded)
                        dissolveBubblesInThroat_(throatIdx);
                    else
                        dissolveBubblesInPore_(poreDofIdx);

                    break;
                }

                // Fallback: if the local saturation reports gas, also put source into continuum.
                if (sn > 0.0)
                {
                    if (debugParticlesInjection_)
                        std::cout << "[Pore " << poreDofIdx << "] " << "has non-wetting phase saturation " << sn << 
                        ", dissolving source directly and removing pore-body bubbles.\n";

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
                    if (pd.detached || pd.dissolving) return;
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

                    // Existing bubble already bigger than detachment volume (before growth).
                    // check for detachment, and if not, add the entire time-step mass to the bubble.
                    if (pd.volume >= detachmentVolume_)
                    {
                        pd.volume = totalGasVolume;
                        pd.remainingTime = 0.0;
                        pd.velocity = 0.0;
                        growthTime = 0.0;

                        const bool canDetach = initialThroatEntryAllowed_(*existingParticle, pd, throatIdx, poreDofIdx);

                        pd.detached = canDetach;
                        pd.stuck = !canDetach;

                        if (canDetach)
                        {
                            if (debugParticles_)
                                std::cout << "[Throat " << throatIdx
                                    << "] Bubble " << *existingBubbleId
                                    << " detached before growth, with radius " << sphericalRadius_(pd.volume) << ".\n";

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
                    }
                    // bubble volume is smaller than detachment volume
                    // check if the bubble can grow entire timestep without detaching.
                    else if (totalGasVolume < detachmentVolume_)
                    {
                        pd.volume = totalGasVolume;
                        pd.remainingTime = 0.0;
                        growthTime = 0.0;
                        if (debugParticlesInjection_)
                            std::cout << "[Throat " << throatIdx << "] " << "Updating bubble " << *existingBubbleId << " with new mass, new radius: " << sphericalRadius_(pd.volume) << "\n";              
                    }
                    else // Bubble reaches detachment size during the remaining source time.
                    {
                        const Scalar sourceVolumeRate = sourceVolume / growthTime;
                        const Scalar neededVolume = detachmentVolume_ - pd.volume;
                        const Scalar tGrow = neededVolume / sourceVolumeRate;

                        // Consume only the gas/time required to reach V_det.
                        pd.volume = detachmentVolume_;
                        sourceVolume = neededVolume;
                        gasSourceMass = sourceVolume * rhoG_;
                        waterSinkMass = gasSourceMass * reactionRatio_;
                        growthTime = std::max(Scalar(0.0), growthTime - tGrow);

                        const bool canDetach = initialThroatEntryAllowed_(*existingParticle, pd, throatIdx, poreDofIdx);

                        if (canDetach)
                        {
                            pd.remainingTime = growthTime;
                            pd.detached = true;
                            pd.stuck = false;
                            pd.velocity = 0.0;

                            if (debugParticles_)
                                std::cout << "[Throat " << throatIdx
                                        << "] Bubble " << *existingBubbleId
                                        << " grew to detachment radius " << sphericalRadius_(pd.volume)
                                        << " and detached. Remaining growth time: " << growthTime << ".\n";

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
                        else
                        {
                            // Stop exactly at V_det. The next while-iteration finds this same bubble with
                            // V >= V_det and lets it grow for the remaining source time.
                            pd.remainingTime = 0.0;
                            pd.detached = false;
                            pd.stuck = true;
                            pd.velocity = 0.0;
                        }
                    }

                    // Existing bubble is done growing. Time for logistics.
                    const Scalar bubbleRadius = sphericalRadius_(pd.volume);
                    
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

                    // Dissolve bubble if it is too large for the pore
                    if (bubbleRadius >= poreRadius)
                    {
                        predictDestructiveEvent_({
                            DestructiveEventType::Dissolve,
                            existingParticle->id(),
                            invalidIndex_,
                            throatIdx,
                            localDofIdx,
                            invalidIndex_,
                            invalidIndex_,
                            DissolutionReason::TooBig
                        });

                        pd.remainingTime = 0.0;

                        updateGlobalBubblePosition_(*existingParticle, pd);
                    }

                    updateGlobalBubblePosition_(*existingParticle, pd);

                    if (growthTime > 0.0)
                        continue;
                    else
                        break;
                }

                // Now we can atually add a new bubble, add guard for single injection case.
                const auto inletPore = poreDofIdx_(throatIdx, localDofIdx);
                if (singleInjection_ && spawnedInletPores_.count(inletPore))
                    break;

                // we can actually nucleate a new bubble, 
                if (cloud_->size(true) >= cloud_->size(false))
                    throw std::runtime_error("PARTICLE POOL IS FULLL!");

                auto& particle = cloud_->spawnParticle();
                auto& pd = data_[particle.id()];
                pd.elementIdx = throatIdx;
                pd.s = inlet.throatPosition;
                pd.initialElementIdx = throatIdx;
                pd.initialS = inlet.throatPosition;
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
                else // spawn and grow bubble until detachment.
                {
                    // modified growth calculation for detachment
                    const Scalar sourceVolumeRate = sourceVolume / growthTime;
                    const Scalar tGrow = detachmentVolume_ / sourceVolumeRate;
                    growthTime = std::max(Scalar(0.0), growthTime - tGrow);
                    sourceVolume = detachmentVolume_;
                    gasSourceMass = sourceVolume * rhoG_;
                    waterSinkMass = gasSourceMass * reactionRatio_;

                    pd.volume = detachmentVolume_;
                    pd.velocity = 0.0;

                    bubbleRadius = sphericalRadius_(detachmentVolume_);
                    const bool canDetach = initialThroatEntryAllowed_(particle, pd, throatIdx, poreDofIdx);

                    if (canDetach)
                    {
                        pd.detached = true;
                        pd.stuck = false;
                        pd.remainingTime = growthTime;

                        if (debugParticles_)
                            std::cout << "[Throat " << throatIdx
                                << "] Spawned bubble detached with radius: " << bubbleRadius << ".\n";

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
                    else
                    {
                        // Remain at exactly V_det for now. Next while-iteration grows this blocked bubble.
                        pd.detached = false;
                        pd.stuck = true;
                        pd.remainingTime = 0.0;

                        if (debugParticles_)
                            std::cout << "[Throat " << throatIdx
                                << "] Spawned bubble stuck with radius: " << bubbleRadius << ".\n";
                    }
                }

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
                if (bubbleRadius >= poreRadius)
                {
                    predictDestructiveEvent_({
                        DestructiveEventType::Dissolve,
                        particle.id(),
                        invalidIndex_,
                        throatIdx,
                        localDofIdx,
                        invalidIndex_,
                        invalidIndex_,
                        DissolutionReason::TooBig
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
    } 

    void moveParticle_(Particle& particle)
    {
        auto& pd = data_[particle.id()];
        if (pd.dissolving)
        {
            pd.remainingTime = 0.0;
            pd.velocity = 0.0;
            const auto localDofIdx = pd.s < 0.5 ? problem_->localDofIdxS0(pd.elementIdx) : problem_->localDofIdxS1(pd.elementIdx);
            predictDestructiveEvent_({ DestructiveEventType::Dissolve, particle.id(), invalidIndex_,
                pd.elementIdx, localDofIdx, invalidIndex_, invalidIndex_, pd.dissolutionReason
            });
            return;
        }
        Scalar iteration = 0;            

        // First check whether a stuck bubble can leave its pore again.
        if (pd.stuck && pd.detached && pd.remainingTime > 0.0)
        {
            const auto sourceThroatIdx = pd.elementIdx;

            std::size_t sourceLocalDofIdx;
            std::size_t poreDofIdx;

            if (pd.s <= 0.0)
            {
                sourceLocalDofIdx = problem_->localDofIdxS0(sourceThroatIdx);
                poreDofIdx = problem_->poreDofIdxS0(sourceThroatIdx);
            }
            else if (pd.s >= 1.0)
            {
                sourceLocalDofIdx = problem_->localDofIdxS1(sourceThroatIdx);
                poreDofIdx = problem_->poreDofIdxS1(sourceThroatIdx);
            }
            else
                DUNE_THROW(Dune::InvalidStateException, "Stuck bubble is not located at a throat endpoint");

            bool dissolveCurrentBubble = false;
            DissolutionReason dissolutionReason = DissolutionReason::Invaded;

            // Re-evaluate ALL throats connected to the pore.
            const auto next = pickNextThroat_(
                sourceThroatIdx,
                sourceLocalDofIdx,
                poreDofIdx,
                pd.volume,
                dissolveCurrentBubble,
                dissolutionReason
            );

            if (!next && dissolveCurrentBubble)
            {
                predictDestructiveEvent_({
                    DestructiveEventType::Dissolve,
                    particle.id(),
                    invalidIndex_,
                    sourceThroatIdx,
                    sourceLocalDofIdx,
                    invalidIndex_,
                    invalidIndex_,
                    dissolutionReason
                });

                pd.remainingTime = 0.0;
                pd.velocity = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            // Still cannot leave the pore.
            if (!next || !next->canEnter)
            {
                pd.velocity = 0.0;
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            // Bubble has become mobile again.
            const auto nextThroatIdx = next->throatIdx;
            const auto entryS = next->entryS;
            const auto nextLocalDofIdx = entryS == 0.0 ? problem_->localDofIdxS0(nextThroatIdx) : problem_->localDofIdxS1(nextThroatIdx);

            if (debugParticles_)
            {
                std::cout << "[Pore " << poreDofIdx << "] Stuck bubble " << particle.id()
                    << " became mobile and enters throat " << nextThroatIdx
                    << ", entryS=" << entryS
                    << ", uAway=" << next->uAway
                    << ".\n";
            }

            // Representation transfer across the pore. This is not bubble counterflux.
            if (sourceThroatIdx != nextThroatIdx || sourceLocalDofIdx != nextLocalDofIdx)
            {
                problem_->removeBubbleVolume(sourceThroatIdx, sourceLocalDofIdx, pd.volume);
                problem_->addBubbleVolume(nextThroatIdx, nextLocalDofIdx, pd.volume);
            }

            emitBubblePoreEvent_(
                BubblePoreEvent::Type::ChangedThroat,
                particle,
                pd,
                poreDofIdx,
                poreDofIdx,
                sourceThroatIdx,
                nextThroatIdx
            );

            pd.elementIdx = nextThroatIdx;
            pd.s = entryS;
            pd.stuck = false;

            updateGlobalBubblePosition_(particle, pd);

            // Do not set remainingTime to zero.
            // The normal movement loop below can now use the remaining time.
        }

        // loop over non-stuck bubbles and move them.
        while (pd.remainingTime > 0.0 && pd.detached && !pd.stuck)
        {
            if (predictDissolveTooLongIfNeeded_(particle.id(), pd))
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

            // If the bubble is already in an invaded throat, dissolve it immediately. 
            auto localDofIdx = (pd.s < 0.5) ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);
            if (isInvaded_(throatIdx))
            {
                predictDestructiveEvent_({
                    DestructiveEventType::Dissolve,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,
                    localDofIdx,
                    invalidIndex_,
                    invalidIndex_,
                    DissolutionReason::Invaded
                });

                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            const Scalar L = poreToPoreDistance_(throatIdx);

            // Calculate bubble velocity in the current throat.
            pd.velocity = bubbleVelocityModel_(throatIdx, pd.volume);

            if (pd.velocity == 0.0)
            {
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }
            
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

            if (sInitial < 0.5 && sNew >= 0.5)
            {
                const auto fromLocalDofIdx = problem_->localDofIdxS0(throatIdx);
                const auto toLocalDofIdx = problem_->localDofIdxS1(throatIdx);

                problem_->moveBubbleVolume(throatIdx, fromLocalDofIdx, toLocalDofIdx, pd.volume);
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
                const auto fromLocalDofIdx = problem_->localDofIdxS1(throatIdx);
                const auto toLocalDofIdx = problem_->localDofIdxS0(throatIdx);

                problem_->moveBubbleVolume(throatIdx, fromLocalDofIdx, toLocalDofIdx, pd.volume);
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

            if (problem_->isInletPore(poreDofIdx))
            {
                const Scalar bubbleRadius = sphericalRadius_(pd.volume);
                const Scalar poreRadius = poreRadius_(throatIdx, localDofIdx);

                if (debugParticles_)
                    std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id()
                            << " reached inlet again."
                            << " bubbleRadius=" << bubbleRadius
                            << ", poreRadius=" << poreRadius << ".\n";

                // If the returning bubble can no longer be represented in the inlet pore, dissolve it
                if (bubbleRadius >= poreRadius)
                {
                    if (debugParticles_)
                        std::cout << "[Throat " << throatIdx << "] Returning inlet bubble " << particle.id()
                                << " is too large for pore " << poreDofIdx
                                << ". Predicting DissolveTooBig.\n";

                    predictDestructiveEvent_({
                        DestructiveEventType::Dissolve,
                        particle.id(),
                        invalidIndex_,
                        throatIdx,
                        localDofIdx,
                        invalidIndex_,
                        invalidIndex_,
                        DissolutionReason::TooBig
                    });

                    pd.remainingTime = 0.0;
                    pd.velocity = 0.0;

                    updateGlobalBubblePosition_(particle, pd);
                    return;
                }

                // Bubble fits in the inlet pore. Keep the existing inlet-return behavior.
                pd.remainingTime = 0.0;
                pd.velocity = 0.0;

                updateGlobalBubblePosition_(particle, pd);
                bubbleCounters_.stuckInlet++;
                return;
            }

            // Bubble has reached the end of the throat. Find next throat and move the bubble.
            bool dissolveCurrentBubble = false;
            DissolutionReason dissolutionReason = DissolutionReason::Invaded;
            const auto next = pickNextThroat_(
                throatIdx,
                localDofIdx,
                poreDofIdx,
                pd.volume,
                dissolveCurrentBubble,
                dissolutionReason
            );
            if (!next && dissolveCurrentBubble)
            {
                predictDestructiveEvent_({
                    DestructiveEventType::Dissolve,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,
                    localDofIdx,
                    invalidIndex_,
                    invalidIndex_,
                    dissolutionReason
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
                        << " Pa, uAway=" << next->uAway << ". Predicting "
                        << (dissolveStuckBubbles_ ? "dissolve-stuck" : "stuck")
                        << " event.\n";
                }

                predictDestructiveEvent_({
                    dissolveStuckBubbles_ ? DestructiveEventType::Dissolve : DestructiveEventType::Stuck,
                    particle.id(),
                    invalidIndex_,
                    throatIdx,              // current/source throat
                    localDofIdx,            // source SCV at shared pore
                    next->throatIdx,        // preferred throat
                    poreDofIdx,             // shared pore
                    dissolveStuckBubbles_ ? DissolutionReason::Stuck : DissolutionReason::None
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
            const auto nextLocalDofIdx = entryS == 0.0 ? problem_->localDofIdxS0(nextThroatIdx) : problem_->localDofIdxS1(nextThroatIdx);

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

    bool initialThroatEntryAllowed_(
        const Particle& particle,
        const ParticleData& pd,
        std::size_t throatIdx,
        std::size_t sourcePoreIdx) const
    {
        const auto entry = evaluateThroatChoice_(throatIdx, sourcePoreIdx, pd.volume);

        if (entry.canEnter)
            return true;

        if (debugParticles_)
        {
            std::cout << "[Throat " << throatIdx << "] Source bubble "
                << particle.id() << " cannot enter its inlet throat."
                << " Driving pressure=" << entry.drivingPressure
                << " Pa, required capillary pressure=" << entry.capillaryEntryPressure
                << " Pa, uAway=" << entry.uAway
                << ". Keeping bubble attached to the source pore.\n";
        }

        return false;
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
        // Allow a test to bypass only the pressure threshold, while retaining the direction check.
        static const bool enforceCapillaryEntryPressure = getParam<bool>("Particles.EnforceCapillaryEntryPressure", true);
        const bool canEnter = uAway > 0.0 && (!enforceCapillaryEntryPressure || !requiresDeformation || drivingPressure >= capillaryEntryPressure);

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
                    DissolutionReason& dissolutionReason)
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
            dissolutionReason = DissolutionReason::TooBig;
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
            dissolutionReason = DissolutionReason::Invaded;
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
                dissolutionReason = DissolutionReason::Invaded;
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

    void dissolveBubblesInThroat_(std::size_t throatIdx) // The function can be used for any throat (not just inlet). 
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
        };

        std::vector<DissolveCandidate> candidates;

        cloud_->forEachActiveParticle([&](auto& particle)
        {
            const auto id = particle.id();
            const auto& pd = data_[id];

            if (pd.dissolving)
                return;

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
                DestructiveEventType::Dissolve,
                particle.id(),
                invalidIndex_,
                c.throatIdx,
                c.localDofIdx,
                invalidIndex_,
                invalidIndex_,
                DissolutionReason::Invaded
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
            if (pd.detached || pd.dissolving)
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
                DestructiveEventType::Dissolve,
                particle.id(),
                invalidIndex_,
                c.throatIdx,
                c.localDofIdx,
                invalidIndex_,
                invalidIndex_,
                DissolutionReason::Invaded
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

            if (!pd.detached || pd.dissolving || terminalEventPredictedFor_(id))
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

    bool predictDissolveStuckTooBigIfNeeded_(std::size_t bubbleId, ParticleData& pd)
    {
        if (pd.volume <= 0.0 || !pd.stuck)
            return false;

        const auto throatIdx = pd.elementIdx;
        std::size_t localDofIdx;
        if (pd.s <= 0.0)
            localDofIdx = problem_->localDofIdxS0(throatIdx);
        else if (pd.s >= 1.0)
            localDofIdx = problem_->localDofIdxS1(throatIdx);
        else
            DUNE_THROW(Dune::InvalidStateException, "predictDissolveStuckTooBigIfNeeded_: stuck bubble is not at a throat endpoint");

        const Scalar bubbleRadius = sphericalRadius_(pd.volume);
        const Scalar poreRadius = poreRadius_(throatIdx, localDofIdx);

        if (bubbleRadius < poreRadius)
            return false;

        if (debugParticles_)
        {
            std::cout << "[Throat " << throatIdx << "] Stuck bubble " << bubbleId
                << " is too large for the pore."
                << " bubbleRadius=" << bubbleRadius
                << ", poreRadius=" << poreRadius
                << ". Predicting DissolveTooBig.\n";
        }

        predictDestructiveEvent_({
            DestructiveEventType::Dissolve,
            bubbleId,
            invalidIndex_,
            throatIdx,
            localDofIdx,
            invalidIndex_,
            invalidIndex_,
            DissolutionReason::TooBig
        });

        pd.remainingTime = 0.0;
        pd.velocity = 0.0;

        return true;
    }

    bool predictDissolveTooLongIfNeeded_(std::size_t bubbleId, ParticleData& pd)
    {
        if (pd.volume <= 0.0 || !pd.detached || terminalEventPredictedFor_(bubbleId))
            return false;

        const auto throatIdx = pd.elementIdx;
        const Scalar bubbleLength = BubbleModel::length(sphericalRadius_(pd.volume), throatRadius_(throatIdx));
        const Scalar poreToPoreDistance = poreToPoreDistance_(throatIdx);

        if (bubbleLength < poreToPoreDistance)
            return false;

        const auto localDofIdx = pd.s < 0.5 ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);

        if (debugParticles_)
        {
            std::cout << "[Throat " << throatIdx << "] Bubble " << bubbleId
                << " is longer than the pore-to-pore distance."
                << " bubbleLength=" << bubbleLength
                << ", poreToPoreDistance=" << poreToPoreDistance
                << ". Predicting dissolution into both throat pores.\n";
        }

        predictDestructiveEvent_({
            DestructiveEventType::Dissolve,
            bubbleId,
            invalidIndex_,
            throatIdx,
            localDofIdx,
            invalidIndex_,
            invalidIndex_,
            DissolutionReason::TooLong
        });
        bubbleCounters_.predictedDissolveTooLong++;

        pd.remainingTime = 0.0;
        pd.velocity = 0.0;

        return true;
    }

    struct MergeLocation
    {
        std::size_t throatIdx;
        Scalar s;
    };

    std::size_t localDofAtPore_( std::size_t throatIdx, std::size_t poreDofIdx) const
    {
        if (problem_->poreDofIdxS0(throatIdx) == poreDofIdx)
            return problem_->localDofIdxS0(throatIdx);

        if (problem_->poreDofIdxS1(throatIdx) == poreDofIdx)
            return problem_->localDofIdxS1(throatIdx);

        DUNE_THROW(Dune::InvalidStateException, "Throat is not connected to requested pore");
    }

    Scalar distanceFromPore_(const ParticleData& pd, std::size_t poreDofIdx) const
    {
        const auto throatIdx = pd.elementIdx;
        const Scalar L = poreToPoreDistance_(throatIdx);

        if (problem_->poreDofIdxS0(throatIdx) == poreDofIdx)
            return pd.s * L;

        if (problem_->poreDofIdxS1(throatIdx) == poreDofIdx)
            return (1.0 - pd.s) * L;

        DUNE_THROW(Dune::InvalidStateException, "Bubble throat is not connected to shared pore");
    }

    Scalar sFromDistanceFromPore_(std::size_t throatIdx, std::size_t poreDofIdx, Scalar distance) const
    {
        const Scalar L = poreToPoreDistance_(throatIdx);
        const Scalar xi = std::clamp(distance / L, Scalar(0.0), Scalar(1.0));

        if (problem_->poreDofIdxS0(throatIdx) == poreDofIdx)
            return xi;

        if (problem_->poreDofIdxS1(throatIdx) == poreDofIdx)
            return 1.0 - xi;

        DUNE_THROW(Dune::InvalidStateException, "Throat is not connected to shared pore");
    }

    MergeLocation mergedLocation_(const ParticleData& a, const ParticleData& b, std::size_t sharedPoreIdx) const
    {
        const Scalar totalVolume = a.volume + b.volume;

        if (totalVolume <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "Cannot merge bubbles with zero total volume");

        // Same throat: ordinary volume-weighted center.
        if (a.elementIdx == b.elementIdx)
            return {a.elementIdx, (a.volume*a.s + b.volume*b.s) / totalVolume};

        if (sharedPoreIdx == invalidIndex_)
            DUNE_THROW(Dune::InvalidStateException, "Cross-throat merge has no shared pore");

        const Scalar dA = distanceFromPore_(a, sharedPoreIdx);
        const Scalar dB = distanceFromPore_(b, sharedPoreIdx);

        // A is negative, B is positive along the broken A-pore-B path.
        const Scalar qMerged = (-a.volume*dA + b.volume*dB) / totalVolume;

        if (qMerged <= 0.0)
            return {a.elementIdx, sFromDistanceFromPore_(a.elementIdx, sharedPoreIdx,-qMerged)};

        return {b.elementIdx, sFromDistanceFromPore_(b.elementIdx, sharedPoreIdx, qMerged)};
    }

    void transferMergeContribution_(const ParticleData& source,
        Scalar sourceVolume,
        const MergeLocation& destination,
        std::size_t sharedPoreIdx)
    {
        const auto sourceThroat = source.elementIdx;
        const auto destThroat = destination.throatIdx;
        const auto oldLocalDof = source.s < 0.5 ? problem_->localDofIdxS0(sourceThroat) : problem_->localDofIdxS1(sourceThroat);
        const auto newLocalDof = destination.s < 0.5 ? problem_->localDofIdxS0(destThroat) : problem_->localDofIdxS1(destThroat);

        // Same throat: only SCV bookkeeping may be necessary.
        if (sourceThroat == destThroat)
        {
            if (oldLocalDof != newLocalDof)
                problem_->moveBubbleVolume(sourceThroat, oldLocalDof, newLocalDof, sourceVolume);
            return;
        }

        if (sharedPoreIdx == invalidIndex_)
            DUNE_THROW(Dune::InvalidStateException, "Cross-throat merge has no shared pore");

        const auto sourcePoreLocal = localDofAtPore_(sourceThroat, sharedPoreIdx);
        const auto destPoreLocal = localDofAtPore_(destThroat, sharedPoreIdx);

        // Bring the absorbed contribution to the common pore in its original throat.
        if (oldLocalDof != sourcePoreLocal)
            problem_->moveBubbleVolume(sourceThroat, oldLocalDof, sourcePoreLocal, sourceVolume);

        // Representation transfer across the pore itself.
        problem_->removeBubbleVolume(sourceThroat, sourcePoreLocal, sourceVolume);
        problem_->addBubbleVolume(destThroat, destPoreLocal, sourceVolume);

        // If the new center belongs to the other half of the destination throat, move the contribution there.
        if (destPoreLocal != newLocalDof)
            problem_->moveBubbleVolume(destThroat, destPoreLocal, newLocalDof, sourceVolume);
    }

    std::size_t chooseMergeSurvivor_(std::size_t firstId, std::size_t secondId) const
    {
        const auto& a = data_[firstId];
        const auto& b = data_[secondId];

        // Preserve your existing preference for an already-stuck ID.
        if (a.stuck != b.stuck)
            return a.stuck ? firstId : secondId;

        if (a.volume != b.volume)
            return a.volume > b.volume ? firstId : secondId;

        return std::min(firstId, secondId);
    }

    void deactivateParticle_(Particle& particle, ParticleData& pd)
    {
        cloud_->deactivateParticle(particle);
        pd.remainingTime = 0.0;
        pd.velocity = 0.0;
        pd.volume = 0.0;
        pd.detached = false;
        pd.stuck = false;
        pd.dissolving = false;
        pd.dissolutionReason = DissolutionReason::None;
    }

    bool mergePair_(const DestructiveEvent& event,
        std::size_t firstId, std::size_t secondId,
        Particle& firstParticle, Particle& secondParticle)
    {
        if (firstId == secondId)
            return true;

        // Snapshot because data_ will be modified below.
        const ParticleData firstOld = data_[firstId];
        const ParticleData secondOld = data_[secondId];

        if (firstOld.dissolving || secondOld.dissolving)
            return false;

        const Scalar totalVolume = firstOld.volume + secondOld.volume;

        if (totalVolume <= 0.0)
            return false;

        const bool sameThroat = firstOld.elementIdx == secondOld.elementIdx;
        const auto sharedPoreIdx = sameThroat ? invalidIndex_ : event.sharedPoreIdx;

        MergeLocation location;
        // Important current-model exception: pd.stuck currently requires s == 0 or 1 in moveParticle_().
        if (firstOld.stuck || secondOld.stuck)
        {
            const auto anchorId = chooseMergeSurvivor_(firstId, secondId);
            const auto& anchor = anchorId == firstId ? firstOld : secondOld;
            location = {anchor.elementIdx, anchor.s};
        }
        else
        {
            location = mergedLocation_(firstOld, secondOld, sharedPoreIdx);
        }

        const auto keepId = chooseMergeSurvivor_(firstId, secondId);
        const auto killId = keepId == firstId ? secondId : firstId;
        auto& keepParticle = keepId == firstId ? firstParticle : secondParticle;
        auto& killParticle = killId == firstId ? firstParticle : secondParticle;
        auto& keepData = data_[keepId];
        auto& killData = data_[killId];

        // Put both old contributions into the final representation.
        transferMergeContribution_(firstOld, firstOld.volume, location, sharedPoreIdx);
        transferMergeContribution_(secondOld, secondOld.volume, location, sharedPoreIdx);

        const Scalar mergedRemainingTime = (firstOld.volume*firstOld.remainingTime + secondOld.volume*secondOld.remainingTime) / totalVolume;
        const bool mergedStuck = firstOld.stuck || secondOld.stuck;

        keepData.elementIdx = location.throatIdx;
        keepData.s = location.s;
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
            keepData.velocity = bubbleVelocityModel_(location.throatIdx, totalVolume);
        }

        updateGlobalBubblePosition_(keepParticle, keepData);
        deactivateParticle_(killParticle, killData);

        mergedSurvivorByBubbleId_[firstId] = keepId;
        mergedSurvivorByBubbleId_[secondId] = keepId;

        ++bubbleCounters_.merged;

        emitBubblePoreEvent_(
            BubblePoreEvent::Type::Merged,
            keepId,
            totalVolume,
            sharedPoreIdx,
            sharedPoreIdx,
            killId == firstId ? firstOld.elementIdx : secondOld.elementIdx,
            location.throatIdx
        );

        return true;
    }

    void applySelectedMergeEvents_()
    {
        std::unordered_map<std::size_t, Particle*> activeParticles;

        cloud_->forEachActiveParticle([&](auto& particle)
        {
            activeParticles[particle.id()] = &particle;
        });

        std::unordered_set<std::size_t> touchedBubbleIds;

        const auto applyMergeEvent = [&](const DestructiveEvent& event)
        {
            if (!destructiveEventPredicted_(event))
                return;

            const auto firstId = mergedSurvivor_(event.bubbleId);
            const auto secondId = mergedSurvivor_(event.otherBubbleId);

            // Already part of the same merged component.
            if (firstId == secondId)
            {
                resolvedDestructiveEvents_.push_back(event);
                return;
            }

            const auto firstIt = activeParticles.find(firstId);
            const auto secondIt = activeParticles.find(secondId);

            if (firstIt == activeParticles.end() || secondIt == activeParticles.end())
                return;

            if (!mergePair_(event, firstId, secondId, *firstIt->second, *secondIt->second))
                return;

            touchedBubbleIds.insert(firstId);
            touchedBubbleIds.insert(secondId);

            const auto survivorId = mergedSurvivor_(firstId);
            const auto killedId = survivorId == firstId ? secondId : firstId;

            activeParticles.erase(killedId);

            mergedSurvivorByBubbleId_[event.bubbleId] = survivorId;
            mergedSurvivorByBubbleId_[event.otherBubbleId] = survivorId;

            resolvedDestructiveEvents_.push_back(event);
        };

        // 1. Same-throat merges first.
        for (const auto& event : selectedDestructiveEvents_)
        {
            if (event.type == DestructiveEventType::Merge && event.sharedPoreIdx == invalidIndex_)
                applyMergeEvent(event);
        }

        // 2. Cross-throat merges afterwards.
        for (const auto& event : selectedDestructiveEvents_)
        {
            if (event.type == DestructiveEventType::Merge && event.sharedPoreIdx != invalidIndex_)
                applyMergeEvent(event);
        }

        // Check only the FINAL merged bubbles for the representation-length limit.
        std::unordered_set<std::size_t> finalSurvivors;

        for (const auto id : touchedBubbleIds)
        {
            const auto survivorId = mergedSurvivor_(id);

            if (activeParticles.count(survivorId))
                finalSurvivors.insert(survivorId);
        }

        for (const auto survivorId : finalSurvivors)
        {
            auto& pd = data_[survivorId];
            if (predictDissolveTooLongIfNeeded_(survivorId, pd))
                continue;

            if (pd.stuck)
                predictDissolveStuckTooBigIfNeeded_(survivorId, pd);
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
            // Ignore ordinary attached source bubbles. An attached bubble that
            // has reached detachment size but failed inlet entry is marked
            // stuck and obstructs its assigned inlet throat.
            if (!pd.detached && !pd.stuck && !pd.dissolving)
                return;

            const auto throatIdx = pd.elementIdx;

            if (throatIdx >= numThroats)
                DUNE_THROW(Dune::InvalidStateException, "Invalid throat index in particle data");

            const Scalar rBubble = sphericalRadius_(pd.volume);
            const Scalar Rt = throatRadius_(throatIdx);
            const Scalar g = problem_->gAligned(throatIdx);

            bubblesInThroat[throatIdx] = true;
            if (!pd.stuck && !pd.dissolving)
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
                    DUNE_THROW(Dune::InvalidStateException, "Unexpected localDofIdx in cacheGeometryRadii_");

                poreRadiusCached_[throatIdx][localDofIdx] = spatialParams_->poreInscribedRadius(element, scv, dummySol);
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
    PoreGasInfoCallback getAcceptedPoreGasInfo_;
    BubblePoreEventCallback bubblePoreEventCallback_;
    ThroatGeometryCallback throatLength_;
    ThroatGeometryCallback poreToPoreDistance_;
    ThroatFluxCallback getWettingThroatFlux_;
    ThroatPressureDropCallback getThroatPressureDrop_;
    bool doActivateParticlesAtInlet_ = true;
    bool singleInjection_;
    bool dissolveStuckBubbles_;
    std::unordered_set<std::size_t> spawnedInletPores_;
    bool useBuoyancy_, useAdvection_, particleLogging_;
    bool debugParticles_ = false;
    bool debugDissolution_ = false;
    Scalar dissolutionSaturationLimit_;
    std::vector<std::size_t> dissolutionDiagnosticPores_;
    std::vector<std::string> dissolutionDiagnostics_;
    bool debugParticlesInjection_ = false;
    std::vector<Scalar> throatRadiusCached_;
    std::vector<std::array<Scalar, 2>> poreRadiusCached_;
    Scalar fixedBubbleVelocity_;
    Scalar muL_, muG_, rhoL_, rhoG_, drho_, surfaceTension_;
    Scalar oxygenFlux_, clSurfaceArea_, sourceDensity_, reactionRatio_, detachmentRadius_, detachmentVolume_;
    Scalar fullDt_ = 0.0;
    BubbleCounters bubbleCounters_;
    DestructiveEvents selectedDestructiveEvents_;
    DestructiveEvents predictedDestructiveEvents_;
    DestructiveEvents resolvedDestructiveEvents_;
    std::unordered_map<std::size_t, std::size_t> mergedSurvivorByBubbleId_;
};

} // end namespace Dumux

#endif
