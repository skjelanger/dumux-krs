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

    using PorePressureCallback = std::function<std::pair<Scalar, Scalar>(std::size_t poreDofIdx)>;
    using ThroatGeometryCallback = std::function<Scalar(std::size_t)>;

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
        double changedThroatPressureCorrection; // for adjusting bubble velocity when changing throats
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
        bool bubbleSpawned;
        std::mt19937 rndGen;
        Scalar fullDt = 0.0;
    };

    struct CloudCompareResult
    {
        bool sameActiveParticles = true;
        Scalar maxPositionError = 0.0;
        Scalar maxVelocityError = 0.0;
        Scalar maxSError = 0.0;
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
        particleLogging_ = getParam<bool>("Particles.Logging");
        fixedBubbleSize_ = getParam<Scalar>("Particles.FixedBubbleSize");

        useBuoyancy_ = getParam<bool>("BubbleVelocityModel.UseBuoyancy");
        useAdvection_ = getParam<bool>("BubbleVelocityModel.UseAdvection");
        fixedBubbleVelocity_ = getParam<Scalar>("BubbleVelocityModel.FixedVelocity");

        // calculate detachment radius
        const Scalar contactRadius = getParam<Scalar>("Component.ContactRadius");
        const Scalar gForce = getParam<Scalar>("Problem.gForce");
        const Scalar surfaceTension = getParam<Scalar>("SpatialParams.SurfaceTension");
        
        if (gForce == 0.0)
            detachmentRadius_ = 10e-6;
        else if (gForce > 0.0)
            detachmentRadius_ = std::pow((3*contactRadius*surfaceTension / (2*gForce*9.81*(rhoL_ - rhoG_))), 1.0/3.0);
        std::cout << "Detachment radius: " << detachmentRadius_ << ".\n";

        initializeData_();
    }
    // run is more of a "step" where we iterate one dt.
    void run(const double dt, const double fullDt)
    {
        data_.resize(cloud_->size(false));
        fullDt_ = fullDt;

        // save intial position
        cloud_->forEachActiveParticle([&](auto& p){
            auto& pd = data_[p.id()];
            pd.initialS = pd.s;
            pd.initialElementIdx = pd.elementIdx;
        });

        // activate new particles at the inlet
        if (doActivateParticlesAtInlet_)
        {
            std::cout << "\n===== INJECTING GAS =====\n";
            activateParticlesAtInlet(dt);
        }

        // move the particles with the given velocity field through the grid
        std::cout << "\n===== MOVING BUBBLES =====\n";
        cloud_->forEachActiveParticle([&](auto& p){
            moveParticle_(p, dt);
        });

        mergeCloseBubbles_();
        constructBubbleThroatState_();
    }

    void setInvadedCallback(InvadedCallback f) { isInvaded_ = std::move(f); }
    void setGetPoreGasInfoCallback(PoreGasInfoCallback cb) { getPoreGasInfo_ = std::move(cb); }
    void setGetPorePressureCallback(PorePressureCallback cb) { getPorePressure_ = std::move(cb); }
    void setThroatLengthCallback(ThroatGeometryCallback cb) { throatLength_ = std::move(cb); }
    void setPoreToPoreDistanceCallback(ThroatGeometryCallback cb) { poreToPoreDistance_ = std::move(cb); }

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
            Dissolved,
            Exited,
            Merged,
            Moving
        };

        Type type;

        std::size_t bubbleId;
        double volume;
        double dt;
        std::size_t fromPore;
        std::size_t toPore;
        std::size_t fromThroat;
        std::size_t toThroat;
        double velocity = 0.0;
    };

    using BubblePoreEventCallback = std::function<void(const BubblePoreEvent&)>;
    void setBubblePoreEventCallback(BubblePoreEventCallback cb) { bubblePoreEventCallback_ = std::move(cb); }

    Scalar bubbleRadius(const ParticleData& pd) const { return sphericalRadius_(pd.volume); }

    CloudState getCloud() const
    {
        return CloudState{
            *cloud_,
            data_,
            bubbleCounters_,
            doActivateParticlesAtInlet_,
            bubbleSpawned_,
            rndGen_,
            fullDt_
        };
    }

    void restoreCloud(const CloudState& state)
    {
        *cloud_ = state.cloud;
        data_ = state.data;
        bubbleCounters_ = state.bubbleCounters;
        doActivateParticlesAtInlet_ = state.doActivateParticlesAtInlet;
        bubbleSpawned_ = state.bubbleSpawned;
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
            result.maxPositionError = std::numeric_limits<Scalar>::max();
            result.maxVelocityError = std::numeric_limits<Scalar>::max();
            result.maxSError = std::numeric_limits<Scalar>::max();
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
                result.maxPositionError = std::numeric_limits<Scalar>::max();
                result.maxVelocityError = std::numeric_limits<Scalar>::max();
                result.maxSError = std::numeric_limits<Scalar>::max();
                return result;
            }

            if (!activeA[id])
                continue;

            const auto& pdA = a.data[id];
            const auto& pdB = b.data[id];

            if (pdA.elementIdx != pdB.elementIdx)
            {
                result.sameActiveParticles = false;
                result.maxPositionError = std::numeric_limits<Scalar>::max();
                result.maxVelocityError = std::numeric_limits<Scalar>::max();
                result.maxSError = std::numeric_limits<Scalar>::max();
                return result;
            }

            result.maxSError = std::max(result.maxSError, std::abs(pdA.s - pdB.s));
            result.maxVelocityError = std::max(result.maxVelocityError, std::abs(pdA.velocity - pdB.velocity));
            result.maxPositionError = std::max(result.maxPositionError, std::abs(pdA.s - pdB.s) * poreToPoreDistance_(pdA.elementIdx));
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

                Scalar sn = 0.0, Vp = 0.0;
                std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdx);
                const Scalar poreRadius = poreRadius_(throatIdx, localDofIdx);
                const Scalar r_t = throatRadius_(throatIdx);
                const Scalar L_t = poreToPoreDistance_(throatIdx);

                // calculate the bubble radius based on the available gas in the pore.
                const Scalar gasSourceMass = dt * sourceDensity_ * Vp; // kg 
                const Scalar sourceVolume = gasSourceMass / rhoG_; // m^3
                Scalar bubbleRadius = sphericalRadius_(sourceVolume);
                Scalar bubbleLength = BubbleModel::length(sphericalRadius_(sourceVolume), r_t);

                const Scalar waterSinkMass = gasSourceMass * reactionRatio_; // kg

                // If the throat is already invaded, we add the gas directly in the gas phase.
                if (isInvaded_(throatIdx))
                {
                    std::cout << "[Throat " << throatIdx << "] " << " already invaded, dissolving source directly.\n";
                    problem_->addGasMass(throatIdx, localDofIdx, gasSourceMass);
                    problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                    problem_->gasStats().continuumGasMassAdded += gasSourceMass;

                    // iterate over all bubbles, if they are in the invaded throat, we dissolve them.
                    dissolveBubblesInThroat_(throatIdx);
                    continue;
                }

                // If there is a non-wetting phase saturation in the pore, we add the gas directly to the gas phase.
                if (sn > 0.0)
                {
                    std::cout << "[Pore " << localDofIdx << "] " << " has non-wetting phase saturation "<< sn <<", dissolving source directly.\n";
                    problem_->addGasMass(throatIdx, localDofIdx, gasSourceMass);
                    problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                    problem_->gasStats().continuumGasMassAdded += gasSourceMass;
                    continue;
                }

                // Look for existing bubbles within the pore-body
                Particle* existingParticle = nullptr;
                std::optional<std::size_t> existingBubbleId;
                
                int found = 0;
                cloud_->forEachActiveParticle([&](auto& particle){
                    const auto id = particle.id();
                    auto& pd = data_[id];
                    if (pd.elementIdx != throatIdx) return;
                    if (!bubbleIsInPoreBody_(throatIdx, localDofIdx, pd, poreRadius)) return;
                    ++found;
                    if (found == 1) { existingParticle = &particle; existingBubbleId = id; }
                });

                if (found > 1)
                    throw std::runtime_error("More than one bubble found within pore-body boundaries!");

                // Bubble already exist, add the gas directly to the existing bubble.
                if (existingParticle && existingBubbleId)
                {
                    auto& pd = data_[*existingBubbleId];
                    const auto totalGasVolume = sourceVolume + pd.volume;
                    bubbleRadius = sphericalRadius_(totalGasVolume);
                    bubbleLength = BubbleModel::length(sphericalRadius_(totalGasVolume), r_t);

                    if (bubbleRadius >= poreRadius || bubbleLength >= L_t)
                    {
                        std::cout << "[Throat " << throatIdx << "] " << "New gas supplied to bubble made it too big, dissolving gas.\n";

                        // dissolve the source gas and pre-existing bubble
                        const Scalar bubbleMass = (pd.volume * rhoG_);
                        Scalar totalGasMass = bubbleMass + gasSourceMass;
                        problem_->addGasMass(throatIdx, localDofIdx, totalGasMass);
                        problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                        problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume); // removing volume occupied by pre-existing bubble. The new sourceVolume is not in bubble form so we can ignore that.
                        problem_->gasStats().continuumGasMassAdded += gasSourceMass;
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
                    }
                    else if (pd.s == 0.0) // if the bubble is exactly at the inlet we can assume it can grow without moving. 
                    {
                        std::cout << "[Throat " << throatIdx << "] " << "Updating bubble " << *existingBubbleId << " with new mass, new radius: " << bubbleRadius << "\n";              
                        pd.elementIdx = throatIdx;
                        pd.volume = totalGasVolume;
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
                    }
                    updateGlobalBubblePosition_(*existingParticle, pd);
                    continue;
                }

                // Now we can atually add a new bubble, add guard for single injection case.
                if (singleInjection_ && bubbleSpawned_)
                    continue;

                // check if the new bubble is too big to move away from the current pore body.
                // TODO: Review when a bubble is too large for a throat...).
                if (bubbleRadius >= poreRadius || bubbleLength >= L_t) 
                {
                    std::cout << "[Throat " << throatIdx << "] " << "Too big source, dissolving directly.\n";
                    problem_->addGasMass(throatIdx, localDofIdx, gasSourceMass);
                    problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                    problem_->gasStats().continuumGasMassAdded += gasSourceMass;
                }

                // we can actually nucleate a new bubble, 
                else 
                {
                    auto& particle = cloud_->spawnParticle();

                    auto& pd = data_[particle.id()];
                    pd.elementIdx = throatIdx;
                    pd.s = 0.0;
                    pd.velocity = 0.0;
                    pd.remainingTime = dt;
                    pd.volume = sourceVolume;
                    updateGlobalBubblePosition_(particle, pd);
                    problem_->addBubbleVolume(throatIdx, localDofIdx, sourceVolume);
                    problem_->addLiquidMass(throatIdx, localDofIdx, -waterSinkMass);
                    problem_->gasStats().bubbleGasMassAdded += gasSourceMass;
                    problem_->addBubbleInjectedGasMass(throatIdx, localDofIdx, gasSourceMass);
                    std::cout << "[Throat " << throatIdx << "] " << "Spawned bubble with radius: " << sphericalRadius_(pd.volume) << "\n";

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
                }
            }
            if (singleInjection_)
                bubbleSpawned_ = true;
        }
        else if (randomSource_){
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
                problem_->addBubbleVolume(throatIdx, localDofIdx, pd.volume);

                const Scalar bubbleMass = pd.volume * rhoG_;
                problem_->gasStats().bubbleGasMassAdded += bubbleMass;
                problem_->addBubbleInjectedGasMass(throatIdx, localDofIdx, bubbleMass);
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

    void moveParticle_(Particle& particle, const Scalar dt)
    {
        auto& pd = data_[particle.id()];
        pd.remainingTime = dt;
        pd.changedThroatPressureCorrection = 0.0;
        Scalar iteration = 0;            
        Scalar bubbleRadius = sphericalRadius_(pd.volume);

        while (pd.remainingTime > 0.0 && bubbleRadius >= detachmentRadius_)
        {
            iteration += 1;
            if (iteration > 2)
                std::cout << "Moving bubbles iteration: " << iteration << ".\n";
            if (iteration == 3)
                bubbleCounters_.multipleThroatJumps++;            
            const auto throatIdx = pd.elementIdx;

            // If the bubble is already in an invaded throat, dissolve it immediately. TODO: can probably be removed if dissolving bubbles when invasion happens.
            auto localDofIdx = (pd.s < 0.5) ? problem_->localDofIdxS0(throatIdx) : problem_->localDofIdxS1(throatIdx);
            if (isInvaded_(throatIdx) || (poreRadius_(throatIdx, localDofIdx) <= bubbleRadius))
            {
                const auto poreDofIdx = poreDofIdx_(throatIdx, localDofIdx);
                const Scalar bubbleMass = pd.volume * rhoG_;

                std::cout << "[Throat " << throatIdx << "] Bubble " << particle.id() << " is in invaded throat, or too large, dissolving it in scv " << localDofIdx << ".\n";

                problem_->addGasMass(throatIdx, localDofIdx, bubbleMass);
                problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume);
                problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;
                bubbleCounters_.dissolvedInvaded++;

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
            pd.velocity = bubbleVelocityModel_(throatIdx, pd.volume, pd.changedThroatPressureCorrection);
            
            const Scalar dsdt = pd.velocity / L; // how much s advances per time

            // std::cout << " [ Bubble " << particle.id() << "] "
            //     << "throat=" << throatIdx
            //     << " scv=" << ((pd.s < 0.5) ? "S0" : "S1")
            //     << " s=" << pd.s
            //     << " radius=" << sphericalRadius_(pd.volume)
            //     << " velocity=" << pd.velocity
            //     << '\n';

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

            // temporary updating the bubble position in existing pore-throat. This is probably unneccesary.
            if (sNew >= 1.0) 
                pd.s = 1.0;
            else if (sNew <= 0.0)
                pd.s = 0.0;
            else
            {   
                std::cout << "sNew value: " << sNew << ".\n";
                throw std::runtime_error("Something strange happened with ending position of bubble.");
            }

            // check if this is an outlet.
            localDofIdx = (sNew >= 1.0) ? problem_->localDofIdxS1(throatIdx) : problem_->localDofIdxS0(throatIdx); // this has to be S1, since we now are at the end of the throat.
            const auto poreDofIdx = poreDofIdx_(throatIdx, localDofIdx); // this has to be S1, since we now are at the end of the throat.

            if (problem_->isOutletThroat(throatIdx) || (problem_->isInletThroat(throatIdx) && pd.s == 0.0)) 
            {
                const Scalar bubbleMass = pd.volume * rhoG_;
                if (problem_->isOutletThroat(throatIdx))
                {
                    std::cout << "[Throat " << throatIdx << "] " << "Bubble " << particle.id() << " exited domain at outlet.\n";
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
                }
                else if (problem_->isInletThroat(throatIdx) && pd.s == 0.0)
                {
                    std::cout << "[Throat " << throatIdx << "] " << "Bubble " << particle.id() << " reached inlet again.\n";
                    updateGlobalBubblePosition_(particle, pd);
                    bubbleCounters_.stuckInlet++;
                    pd.remainingTime = 0.0;
                    return;
                }
                else
                    throw std::runtime_error("Neither inlet nor outlet!");

                problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume); 
                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            // Bubble has reached the end of the throat. Find next throat and move the bubble.
            bool dissolveCurrentBubble = false;
            const Scalar changedThroatPressureCorrection = Dumux::BubbleModel::viscousPressure(bubbleRadius, throatRadius_(throatIdx), pd.velocity, muL_);
            const auto next = pickNextThroat_(throatIdx, localDofIdx, poreDofIdx, pd.volume, changedThroatPressureCorrection, dissolveCurrentBubble);
            if (!next && dissolveCurrentBubble)
            {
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
                std::cout << "[Throat " << throatIdx << "] " << "Found no next throat - bubble " << particle.id() << " is stuck in " << localDofIdx <<".\n";
                updateGlobalBubblePosition_(particle, pd);
                pd.remainingTime = 0.0;
                return;
            }

            // Moving bubble to next throat and start at s=0 (bubble volume was already moved)
            const auto nextThroatIdx = next->first;
            const auto entryS = next->second;

            emitBubblePoreEvent_(
                BubblePoreEvent::Type::ChangedThroat,
                particle,
                pd,
                poreDofIdx,
                poreDofIdx,
                throatIdx,
                nextThroatIdx
            );

            pd.changedThroatPressureCorrection += changedThroatPressureCorrection;
            pd.elementIdx = nextThroatIdx;
            pd.s = entryS;
            updateGlobalBubblePosition_(particle, pd);

            // loop continues with leftover remainingTime in the while loop
        }
    }

    std::optional<std::pair<std::size_t, Scalar>>
    pickNextThroat_(std::size_t fromThroatIdx, std::size_t localDofIdx, std::size_t poreDofIdx, Scalar bubbleVolume, Scalar changedThroatPressureCorrection, bool& dissolveCurrentBubble)
    {
        const auto& ranked = problem_->rankedThroatsOfPore(poreDofIdx);

        if (ranked.empty())
            throw std::runtime_error("NO RANKED THROATS FOUND!");

        // 1) dissolve if there is already a non-wetting phase saturation in pore body
        Scalar Sn, Vp;
        std::tie(Sn, Vp) = getPoreGasInfo_(fromThroatIdx, localDofIdx);
        if (Sn > 0.0) {
            std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << " has a nonwetting-saturation " << Sn << ".\n";
            bubbleCounters_.dissolvedInvaded++;
            dissolveCurrentBubble = true;
            return std::nullopt;
        }

        // 2) dissolve if the pore is too small to accomodate the bubble without deformation
        if (sphericalRadius_(bubbleVolume) >= poreRadius_(fromThroatIdx, localDofIdx)) {
            std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << " is too small for bubble radius " << sphericalRadius_(bubbleVolume) << ".\n";
            bubbleCounters_.dissolvedTooBig++;
            dissolveCurrentBubble = true;
            return std::nullopt;
        }

        // 3) dissolve if ANY neighbor (including from) is invaded
        for (int throatIdx : ranked)
        {
            const auto tidx = static_cast<std::size_t>(throatIdx);
            if (isInvaded_(tidx))
            {
                // TODO: ideally, I think this check should not be necessary, but in some cases an invaded body can have a slight negative non-wetting phase saturation,
                // such that the previous condition is not reliably triggered.
                std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << ", neighboring throat " << tidx << " is invaded, dissolving bubbles in throat.\n";
                dissolveBubblesInThroat_(tidx);
                bubbleCounters_.dissolvedInvaded++; // current bubble is not in tidx, so we need to increment manually.
                dissolveCurrentBubble = true;
                return std::nullopt;
            }
        }

        // 4) none invaded and no saturation -> choose best throat
        std::optional<std::pair<std::size_t, Scalar>> bestThroat;
        Scalar bestVelocity = -std::numeric_limits<Scalar>::max();
        bool bestTooSmall = false;      
        for (std::size_t i = 0; i < ranked.size(); ++i)
        {
            const auto tidx = static_cast<std::size_t>(ranked[i]);

            const Scalar r_t = throatRadius_(tidx);
            const Scalar L_t = poreToPoreDistance_(tidx);
            const Scalar bubbleLength = BubbleModel::length(sphericalRadius_(bubbleVolume), r_t);

            // signed velocity along the throat's S0 -> S1 direction
            const Scalar u = bubbleVelocityModel_(tidx, bubbleVolume, changedThroatPressureCorrection);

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

            if (!bestThroat || uAway > bestVelocity) 
            {
                bestThroat = std::make_pair(tidx, entryS);
                bestVelocity = uAway;
                if (bubbleLength >= L_t)
                    bestTooSmall = true;
                else
                    bestTooSmall = false;
            }
        }

        if (bestThroat)
        {
            if (bestTooSmall)
            {
                bubbleCounters_.dissolvedTooBig++;
                std::cout << "[Throat " << fromThroatIdx << "] bubble is too big for best throat " << bestThroat->first << ". Bubble radius: " << sphericalRadius_(bubbleVolume) << ", throat radius: " << throatRadius_(bestThroat->first) << ".\n";
                dissolveCurrentBubble = true;
                return std::nullopt;
            }
            else
            {
                std::cout << "[Throat " << fromThroatIdx << "] bubble moved to throat " << bestThroat->first << " with highest uAway = " << bestVelocity << ".\n";
                return bestThroat;
            }
        }

        // No eligible throats found
        std::cout << "[Throat " << fromThroatIdx << "]" << " No eligible throats for bubble radius: " << sphericalRadius_(bubbleVolume) << ", realted to pore " << poreDofIdx <<
                    "best too small: " << bestTooSmall << ".\n";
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

    void dissolveBubblesInThroat_(std::size_t throatIdx)
    {
        const auto localDofIdxS0 = problem_->localDofIdxS0(throatIdx);
        const auto localDofIdxS1 = problem_->localDofIdxS1(throatIdx);
        // iterate over all bubbles, if they are in the invaded throat, we dissolve them.
        cloud_->forEachActiveParticle([&](auto& particle){
            const auto id = particle.id();
            auto& pd = data_[id];
            if (pd.elementIdx != throatIdx) return;

            const Scalar bubbleMass = pd.volume * rhoG_;
            problem_->gasStats().dissolvedBubbleGasMass += bubbleMass;
            bubbleCounters_.dissolvedInvaded++;

            const auto localDofIdx = (pd.s < 0.5) ? localDofIdxS0 : localDofIdxS1;

            std::cout << "[Throat " << throatIdx << "] " << "Found bubble in invaded throat, dissolving it in scv "<< localDofIdx << ".\n";
            problem_->addGasMass(throatIdx, localDofIdx, bubbleMass);
            problem_->removeBubbleVolume(throatIdx, localDofIdx, pd.volume);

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
        });
    }

    void mergeCloseBubbles_() // todo: what about merging of bubbles if one of them is not detached yet...
    {
        // throatIdx -> list of particle ids
        std::unordered_map<std::size_t, std::vector<std::size_t>> byThroat;
        byThroat.reserve(256);

        cloud_->forEachActiveParticle([&](auto& p){
            const auto id = p.id();
            const auto& pd = data_[id];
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

                const Scalar Vk = keepPd.volume;
                const Scalar Vd = killPd.volume;
                const Scalar Vnew = Vk + Vd;
                const Scalar oldKillS = killPd.s;
                const Scalar oldKeepS = keepPd.s;

                // place merged bubble at volume-weighted position in s
                keepPd.s = (Vk*oldKeepS + Vd*oldKillS) / Vnew;

                // combined viscous pressure correction
                const Scalar totalChangedThroatPressureCorrection = (keepPd.changedThroatPressureCorrection + killPd.changedThroatPressureCorrection);

                keepPd.volume = Vnew;
                keepPd.velocity = bubbleVelocityModel_(throatIdx, keepPd.volume, totalChangedThroatPressureCorrection);

                // remainingTime: set the remainingTime from the volume-weighted values
                keepPd.remainingTime = (Vk * keepPd.remainingTime + Vd*killPd.remainingTime) / Vnew;

                if (!(keepPd.volume > 0.0) || !std::isfinite(keepPd.volume))
                    throw std::runtime_error("Invalid merged bubble volume");

                // Move stored bubble volumes if one of the bubbles was in a different throat than the final bubble
                if ((keepPd.s <= 0.5 && (oldKillS > 0.5 && oldKeepS > 0.5)) || (keepPd.s >= 0.5 && (oldKillS < 0.5 && oldKeepS < 0.5)))
                    throw std::runtime_error("Two bubbles are merging from one side of the throat to the next...");
                else if (keepPd.s >= 0.5 && (oldKillS < 0.5 || oldKeepS < 0.5))
                {
                    const auto moveId = (oldKillS < 0.5) ? killId : keepId; // Find the particleId which is to be moved.
                    const auto movePd = (oldKillS < 0.5) ? killPd : keepPd; // Find the particledata which is to be moved.
                    problem_->moveBubbleVolume(throatIdx, problem_->localDofIdxS0(throatIdx), problem_->localDofIdxS1(throatIdx), movePd.volume);
                    std::cout << "Moving (merging) bubble to new scv (S1) in throat "<< throatIdx << ". Volume: " << movePd.volume << ".\n";

                    emitBubblePoreEvent_(
                        BubblePoreEvent::Type::ChangedThroat,
                        moveId,
                        movePd,
                        poreDofIdx_(throatIdx, problem_->localDofIdxS0(throatIdx)),
                        poreDofIdx_(throatIdx, problem_->localDofIdxS1(throatIdx)),
                        throatIdx,
                        throatIdx
                    );
                }
                else if (keepPd.s <= 0.5 && (oldKillS > 0.5 || oldKeepS > 0.5))
                {
                    const auto moveId = (oldKillS > 0.5) ? killId : keepId; // Find the particleId which is to be moved.
                    const auto movePd = (oldKillS > 0.5) ? killPd : keepPd; // Find the particledata which is to be moved.
                    problem_->moveBubbleVolume(throatIdx, problem_->localDofIdxS1(throatIdx), problem_->localDofIdxS0(throatIdx), movePd.volume);
                    std::cout << "Moving (merging) bubble to new scv (S0) in throat "<< throatIdx << ". Volume: " << movePd.volume << ".\n";

                    emitBubblePoreEvent_(
                        BubblePoreEvent::Type::ChangedThroat,
                        moveId,
                        movePd,
                        poreDofIdx_(throatIdx, problem_->localDofIdxS1(throatIdx)),
                        poreDofIdx_(throatIdx, problem_->localDofIdxS0(throatIdx)),
                        throatIdx,
                        throatIdx
                    );
                }

                // update global position of survivor
                Particle* keepParticlePtr = nullptr;
                Particle* killParticlePtr = nullptr;

                cloud_->forEachActiveParticle([&](auto& p){
                    if (p.id() == keepId) keepParticlePtr = &p;
                    else if (p.id() == killId) killParticlePtr = &p;
                });

                if (keepParticlePtr)
                    updateGlobalBubblePosition_(*keepParticlePtr, keepPd);

                if (killParticlePtr)
                    cloud_->deactivateParticle(*killParticlePtr);

                killPd.remainingTime = 0.0;
                killPd.volume = 0.0;
                bubbleCounters_.merged++;
                std::cout << "Merged bubbles in throat " << throatIdx << ", contact: " << contact << ", crossed: " << crossed << ".\n";

                // TODO: NEED TO HANDLE LOGIC

                emitBubblePoreEvent_(
                    BubblePoreEvent::Type::Merged,
                    keepId,
                    keepPd,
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

        cloud_->forEachActiveParticle([&](const auto& p)
        {
            const auto& pd = data_[p.id()];
            const auto throatIdx = pd.elementIdx;

            if (throatIdx >= numThroats)
                DUNE_THROW(Dune::InvalidStateException, "Invalid throat index in particle data");

            const Scalar rBubble = sphericalRadius_(pd.volume);
            const Scalar Rt = throatRadius_(throatIdx);
            const Scalar Lt = throatLength_(throatIdx); // conductance ratio must use the throat length, not the poreToPore distance

            bubblesInThroat[throatIdx] = true;
            viscousPressureDrop[throatIdx] += Dumux::BubbleModel::viscousPressure(rBubble, Rt, pd.velocity, muL_);
            conductanceRatio[throatIdx] *= Dumux::BubbleModel::conductanceRatio(rBubble, Rt, Lt);
        });

        problem_->setBubbleThroatState(
            std::move(bubblesInThroat),
            std::move(viscousPressureDrop),
            std::move(conductanceRatio)
        );
    }

    Scalar velocityHadamardRybczynski_(Scalar radius) const
    {
        if (radius <= 0.0 || muL_ <= 0.0 || drho_ <= 0.0)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: error in velocityHadamardRybzynski!");

        const Scalar ratio = (muL_ + muG_) / (2.0*muL_ + 3.0*muG_);
        return (2.0/3.0) * (radius*radius * 9.81* drho_ / muL_) * ratio;
    }

    Scalar analyticalThroatConductance_(Scalar throatArea, Scalar throatLength) const
    {
        if (throatArea <= 0.0 || throatLength <= 0.0)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: error in analyticalThroatConductance!");
        return (0.5623/16.0) * (throatArea * throatArea / (muL_ * throatLength));
    }

    // Bubble velocity model: background-water advection + buoyant HR contribution,
    // both reduced by bubble occupancy. Returns signed velocity along problem_->throatDirUp.
    Scalar bubbleVelocityModel_(std::size_t throatIdx, Scalar V_b, Scalar changedThroatPressureCorrection) const
    {
        if (!getPorePressure_)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: getPorePressure_ callback not set");

        if (fixedBubbleVelocity_ != 0.0)
            return fixedBubbleVelocity_;

        const Scalar r_b = sphericalRadius_(V_b);
        const Scalar r_t = throatRadius_(throatIdx);
        if (r_b <= 0.0 || V_b <= 0.0 || r_t <= 0.0)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: bubbleVelocityModel got invalid input!");

        // bubble should be stationary if it is smaller than the detachment radius.
        if (r_b < detachmentRadius_)
            return 0.0;

        const Scalar A_t = (2.0*r_t) * (2.0*r_t);

        Scalar uBuoy = 0.0;
        Scalar uAdv  = 0.0;

        if (useBuoyancy_)
        {
            const Scalar gScale = problem_->gAligned(throatIdx) / 9.81;
            const Scalar uHR = velocityHadamardRybczynski_(r_b) * gScale;
            uBuoy = BubbleModel::buoyancyVelocity(r_b, r_t, uHR);
        }

        if (useAdvection_)
        {
            const Scalar gij = analyticalThroatConductance_(A_t, throatLength_(throatIdx)); // DuMux uses throatLength for the flux, not poretoporedistance
            const Scalar dP = getThroatDrivingPressure_(throatIdx) + changedThroatPressureCorrection;
            const Scalar uW = (gij * dP) / A_t;
            uAdv = BubbleModel::advectionVelocity(r_b, r_t, uW);
        }

        const Scalar uTot = uBuoy + uAdv;
        std::cout << "[Velocity model] Bubble size: " << r_b << " r_t: " << r_t << ", L_t: " << throatLength_(throatIdx) << ", uAdv: " << uAdv << ", uBuoy: " << uBuoy << ", uTot: " << uTot << ".\n";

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

        ev.velocity = std::numeric_limits<Scalar>::quiet_NaN();

        if (type == BubblePoreEvent::Type::Moving)
            ev.velocity = pd.velocity;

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

    Scalar getThroatDrivingPressure_(std::size_t throatIdx) const
    {
        const auto p0 = getPorePressure_(problem_->poreDofIdxS0(throatIdx)).first;
        const auto p1 = getPorePressure_(problem_->poreDofIdxS1(throatIdx)).first;

        const Scalar deltaP = p0 - p1;
        const Scalar hydrostatic = rhoL_ * problem_->gAligned(throatIdx) * poreToPoreDistance_(throatIdx);
        const Scalar viscousPressure = problem_->viscousPressureDropInThroatCached(throatIdx);
        const Scalar drivingPressure = deltaP - hydrostatic; //+ viscousPressure; // positive => driving force from S0 to S1, negative => driving force from S1 to S0

        std::cout << "[Throat " << throatIdx  << "] deltaP: " << deltaP 
                    << ", hydrostatic: " << hydrostatic 
                    <<", viscousPressure: " << viscousPressure 
                    << ", drivingPressure: " << drivingPressure <<  ".\n";
        return drivingPressure;
    }

    Scalar throatRadius_(std::size_t throatIdx) const // TODO: REVIEW THIS FUNCTION
    {
        const auto& element = gridGeometry1D_->element(throatIdx);

        // If your spatial params implement throatCrossSectionalArea, prefer it:
        // BUT it needs elemVolVars. If you don't have vol vars here, use the
        // radius interface only if your implementation ignores elemVolVars.

        // Minimal hack (works if your SpatialParams implementation does NOT actually
        // use elemVolVars for throat geometry):
        struct DummyElemVolVars {} dummy;

        const Scalar r = spatialParams_->throatInscribedRadius(element, dummy);
        return r;
    }

    Scalar poreRadius_(std::size_t throatIdx, std::size_t localDofIdx) const
    {
        const auto& element = gridGeometry1D_->element(throatIdx);

        auto fvGeometry = localView(*gridGeometry1D_);
        fvGeometry.bind(element);

        for (const auto& scv : scvs(fvGeometry))
        {
            if (scv.localDofIndex() == localDofIdx)
            {
                struct DummyElemSol {} dummy;
                return spatialParams_->poreInscribedRadius(element, scv, dummy);
            }
        }

        DUNE_THROW(Dune::InvalidStateException, "poreRadius_: localDofIdx not found in throat element");
    }

    Scalar sphericalRadius_(Scalar V) const { return std::cbrt((3.0 * V) / (4.0 * M_PI)); }
    Scalar sphericalVolume_(Scalar r) const { return (4.0/3.0) * M_PI * r*r*r; }

private:
    std::shared_ptr<const GG1D> gridGeometry1D_;
    std::shared_ptr<Cloud> cloud_;
    std::shared_ptr<const SpatialParams> spatialParams_;
    std::shared_ptr<Problem> problem_;
    std::vector<ParticleData> data_;
    std::vector<bool> bubblesInThroat_;
    std::vector<Scalar> viscousPressureDrop_; // [Pa], signed S0 -> S1
    std::vector<Scalar> conductanceRatio_;
    InvadedCallback isInvaded_;
    PoreGasInfoCallback getPoreGasInfo_;
    PorePressureCallback getPorePressure_;
    BubblePoreEventCallback bubblePoreEventCallback_;
    ThroatGeometryCallback throatLength_;
    ThroatGeometryCallback poreToPoreDistance_;
    bool doActivateParticlesAtInlet_ = true;
    bool randomSource_, singleInjection_, bubbleSpawned_ = false;
    bool useBuoyancy_, useAdvection_, particleLogging_;
    Scalar fixedBubbleVelocity_, fixedBubbleSize_;
    Scalar injectionProbability_;
    Scalar muL_, muG_, rhoL_, rhoG_, drho_;
    Scalar oxygenFlux_, clSurfaceArea_, sourceDensity_, reactionRatio_, detachmentRadius_;
    Scalar fullDt_ = 0.0;
    mutable std::mt19937 rndGen_;
    BubbleCounters bubbleCounters_;
};

} // end namespace Dumux

#endif