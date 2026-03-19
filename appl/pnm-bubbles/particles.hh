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

#include <dune/grid/common/capabilities.hh>

#include <dumux/particles/particle.hh>
#include <dumux/particles/simpleparticlecloud.hh>
#include <dumux/io/particles/writer.hh>

#include <unordered_set>

namespace Dumux {

template<class GG1D, class SpatialParams>
class ParticleAlgorithm
{
    using Particle = Dumux::Particles::Particle<3>;
    using Cloud = Dumux::Particles::SimpleParticleCloud<Particle>;
    using GlobalPosition = Particle::GlobalPosition;
    using Scalar = double;

    using AddGasMassCallback = std::function<void(std::size_t elementIdx, std::size_t localDofIdx, Scalar mGasKg)>;
    using AddLiquidMassCallback = std::function<void(std::size_t elementIdx, std::size_t localDofIdx, Scalar mGasKg)>;
    using InvadedCallback = std::function<bool(std::size_t elementIdx)>;
    using PoreGasInfoCallback = std::function<std::tuple<Scalar, Scalar>(std::size_t elementIdx, std::size_t localDofIdx)>;
    using AddBubbleVolumeCallback    = std::function<void(std::size_t elementIdx, std::size_t localDofIdx, Scalar bubbleVolume)>;
    using RemoveBubbleVolumeCallback = std::function<void(std::size_t elementIdx, std::size_t localDofIdx,  Scalar bubbleVolume)>;   
    using MoveBubbleVolumeCallback = std::function<void(std::size_t elementIdx, std::size_t fromLocalDofIdx, std::size_t toLocalDofIdx, Scalar bubbleVolume)>;
    using ThroatWaterFluxCallback = std::function<Scalar(std::size_t throatIdx)>;

    using GravityFunction = std::function<GlobalPosition(const GlobalPosition&)>;
    using ThroatRanking = std::vector<std::vector<int>>;
    using AlignRanking  = std::vector<std::vector<Scalar>>;

    using PorePressureCallback = std::function<std::pair<Scalar, Scalar>(std::size_t poreDofIdx)>;

    // values stored for each particle
    struct ParticleData
    {
        std::size_t elementIdx; // in which element this particle is
        double s;              // 0..1 along throat, in buoyancy direction
        double sPrev;           // position at start of a run-step
        double eIdxPrev;           // element at start of a run-step
        double remainingTime; // at which time the particle lives
        double radius; // radius of the bubble
    };

    public:
    ParticleAlgorithm(std::shared_ptr<const GG1D> gg,
                    std::shared_ptr<const SpatialParams> spatialParams,
                    GravityFunction gravity,
                    const ThroatRanking& rankedThroats,
                    const AlignRanking& rankedAlign)
    : gridGeometry1D_(std::move(gg))
    , cloud_(std::make_shared<Cloud>())
    , gravity_(std::move(gravity))
    , spatialParams_(std::move(spatialParams))
    , rankedThroatsOfPore_(&rankedThroats)
    , rankedAlignOfPore_(&rankedAlign)
    , bubbleCounter_(0)
    , multipleThroatJumpCounter_(0)
    {
        alpha_ = getParam<Scalar>("Particles.Alpha", 0.85);
        beta_  = getParam<Scalar>("Particles.Beta", 3.2);
        doActivateParticlesAtInlet_ = getParam<bool>("Particles.ActivateParticlesAtInlet", true);
        injectionProbability_ = getParam<Scalar>("Particles.InjectionProbability", 0.20);
        muL_  = getParam<Scalar>("Component.LiquidViscosity", 4.656e-4);  // wetting liquid [Pa s]
        muG_  = getParam<Scalar>("Component.GasViscosity", 2.253e-5);    // gas [Pa s]
        rhoL_ = getParam<Scalar>("Component.LiquidDensity", 983.19);    // wetting liquid [kg/m^3]
        rhoG_ = getParam<Scalar>("Component.GasDensity", 1.156);       // gas [kg/m^3]
        reactionRatio_ = getParam<Scalar>("Component.ReactionRatio", 1.0); // [-]

        oxygenFlux_ = getParam<Scalar>("Problem.OxygenFlux", 1e-3); // [kg/m²s]
        clSurfaceArea_ = getParam<Scalar>("Problem.ClSurfaceArea", 1e-7); // [m²]
        randomSource_ = getParam<bool>("Particles.RandomSource", false);
        singleInjection_ = getParam<bool>("Particles.SingleInjection", false);

        initializeData_();
    }
    // run is more of a "step" where we iterate one dt.
    void run(const double dt)
    {
        data_.resize(cloud_->size(false));

        // save intial position
        cloud_->forEachActiveParticle([&](auto& p){
            auto& pd = data_[p.id()];
            pd.sPrev = pd.s;
            pd.eIdxPrev = pd.elementIdx;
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
    }

    void setAddGasMassCallback(AddGasMassCallback cb) { addGasMass_ = std::move(cb); }
    void setAddLiquidMassCallback(AddLiquidMassCallback cb) { addLiquidMass_ = std::move(cb); }
    void setInvadedCallback(InvadedCallback f) { isInvaded_ = std::move(f); }
    void setGetPoreGasInfoCallback(PoreGasInfoCallback cb) { getPoreGasInfo_ = std::move(cb); }
    void setAddBubbleVolumeCallback(AddBubbleVolumeCallback cb) { addBubbleVolume_ = std::move(cb); }
    void setRemoveBubbleVolumeCallback(RemoveBubbleVolumeCallback cb) { removeBubbleVolume_ = std::move(cb); }
    void setMoveBubbleVolumeCallback(MoveBubbleVolumeCallback cb) { moveBubbleVolume_ = std::move(cb); }
    void setGetThroatWaterFluxCallback(ThroatWaterFluxCallback cb){ getThroatWaterFlux_ = std::move(cb); }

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

        for (auto throatIdx : inletThroats_)
        {
            const auto localDofIdx = findLocalDofIdxS0_(throatIdx);

            Scalar sn=0.0, Vp=0.0;
            std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdx);
            Vsum += Vp;
            ++nInletSCVs;
        }

        sourceDensity_ = (Vsum > 0.0) ? (mDotTot / Vsum) : 0.0;

        std::cout << "Bubble inlet scvs: " << nInletSCVs
                << ", Vsum=" << Vsum << " [m^3]"
                << ", total source=" << mDotTot << " [kg/s]"
                << ", sourceDensity=" << sourceDensity_ << " [kg/m^3s]\n";
    }

    int bubbleCounter() const { return bubbleCounter_; }
    int multipleThroatJumpCounter() const { return multipleThroatJumpCounter_; }

    void setGetPorePressureCallback(PorePressureCallback cb) { getPorePressure_ = std::move(cb); }

    // Return max bubble radius in a throat
    Scalar maxBubbleRadiusInThroat(std::size_t throatIdx)
    {
        if (throatIdx >= throatLength_.size())
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: maxBubbleRadiusInThroat, throatIdx out of range.");

        Scalar rMax = 0.0;

        // IMPORTANT: use the *non-const* cloud iterator if forEachActiveParticle isn't const-qualified
        // (your class provides both cloud() and cloud() const, so call the const one here).
        this->cloud()->forEachActiveParticle([&](const auto& p)
        {
            const auto& pd = data_[p.id()];
            if (pd.elementIdx != throatIdx)
                return;
            // TODO: we can maybe just count the bubbles which are outside the range of the pore-radius. 
            // But lets keep it simple for now - all bubbles are always obstructing flow in the element they belong to. 
            rMax = std::max<Scalar>(rMax, pd.radius);
        });

        return rMax;
    }

    // Public helpers for accessing bubble flux
    std::size_t localDofIdxS0(std::size_t throatIdx) const { return findLocalDofIdxS0_(throatIdx); }
    std::size_t localDofIdxS1(std::size_t throatIdx) const { return findLocalDofIdxS1_(throatIdx); }

private:
    // spawn particles at the inlet during the current dt step
    void activateParticlesAtInlet(const Scalar dt)
    {
        if (inletThroats_.empty())        
            throw std::runtime_error("NO INLET THROATS FOUND!");

        if (cloud_->size(true) >= cloud_->size(false))
            throw std::runtime_error("PARTICLE POOL IS FULLL!");

        if (singleInjection_){ doActivateParticlesAtInlet_ = false; }

        if (!randomSource_)
        {
            for (const auto throatIdx : inletThroats_)
            {
                const auto localDofIdxS0 = findLocalDofIdxS0_(throatIdx);

                Scalar sn = 0.0, Vp = 0.0;
                std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdxS0);
                Scalar Rpore = sphericalRadius_(Vp); // assume spherical pore shape and get radius from volume.

                // calculate the bubble radius based on the available gas in the pore.
                const Scalar sourceMass = dt * sourceDensity_ * Vp; // kg 
                const Scalar sourceVolume = sourceMass / rhoG_; // m^3
                Scalar bubbleRadius = sphericalRadius_(sourceVolume);

                const Scalar sinkMass = sourceMass / reactionRatio_; // kg
                //const Scalar sinkVolume = sinkMass / rhoL_; // m^3

                // If the throat is already invaded, we add the gas directly in the gas phase.
                if (isInvaded_(throatIdx))
                {
                    std::cout << "[Throat " << throatIdx << "] " << " already invaded, dissolving source directly.\n";
                    addGasMass_(throatIdx, localDofIdxS0, sourceMass);
                    addLiquidMass_(throatIdx, localDofIdxS0, -sinkMass);
                    const auto localDofIdxS1 = findLocalDofIdxS1_(throatIdx);

                    // iterate over all bubbles, if they are in the invaded throat, we dissolve them.
                    cloud_->forEachActiveParticle([&](auto& particle){
                        const auto id = particle.id();
                        auto& pd = data_[id];
                        if (pd.elementIdx != throatIdx) return;

                        Scalar bubbleVolume = sphericalVolume_(pd.radius);
                        Scalar bubbleGasMass = bubbleVolume * rhoG_;

                        if (pd.s < 0.5) {
                            std::cout << "[Throat " << throatIdx << "] " << "Found bubble in invaded throat, dissolving it in scv "<< localDofIdxS0 << ".\n";
                            addGasMass_(throatIdx, localDofIdxS0, bubbleGasMass);
                            removeBubbleVolume_(throatIdx, localDofIdxS0, bubbleVolume);
                        } 
                        else {
                            std::cout << "[Throat " << throatIdx << "] " << "Found bubble in invaded throat, dissolving it in scv "<< localDofIdxS1 << ".\n";
                            addGasMass_(throatIdx, localDofIdxS1, bubbleGasMass); 
                            removeBubbleVolume_(throatIdx, localDofIdxS1, bubbleVolume); 
                        }
                        cloud_->deactivateParticle(particle);
                        pd.remainingTime = 0.0;
                    });
                    continue;
                }

                if (sn > 0.0)
                {
                    std::cout << "[Pore " << localDofIdxS0 << "] " << " has non-wetting phase saturation "<< sn <<", dissolving source directly.\n";
                    addGasMass_(throatIdx, localDofIdxS0, sourceMass);
                    addLiquidMass_(throatIdx, localDofIdxS0, -sinkMass);
                    continue;
                }

                // Find existing bubbles within the pore-body
                Particle* existingParticle = nullptr;
                std::optional<std::size_t> existingBubbleId;
                
                int found = 0;
                cloud_->forEachActiveParticle([&](auto& particle){
                    const auto id = particle.id();
                    auto& pd = data_[id];
                    if (pd.elementIdx != throatIdx) return;
                    if (!bubbleIsInPoreBody_(throatIdx, localDofIdxS0, pd, Rpore)) return;
                    ++found;
                    if (found == 1) { existingParticle = &particle; existingBubbleId = id; }
                });

                // warn if there are more than one bubble within the pore-body region
                if (found > 1) std::cout << "WARNING: " << found << " bubbles in pore-body region\n";

                // Bubble already exist, add the gas directly to the existing bubble.
                if (existingParticle && existingBubbleId)
                {
                    auto& pd = data_[*existingBubbleId];
                    const auto totalGasVolume = sourceVolume + sphericalVolume_(pd.radius);
                    bubbleRadius = sphericalRadius_(totalGasVolume);

                    if (bubbleRadius >= throatRadius_(throatIdx))
                    {
                        std::cout << "[Throat " << throatIdx << "] " << "New gas supplied to bubble made it too big, dissolving gas.\n";
                        // dissolve the source gas and pre-existing bubble
                        Scalar totalGasMass = (sphericalVolume_(pd.radius) * rhoG_) + sourceMass;
                        addGasMass_(throatIdx, localDofIdxS0, totalGasMass);
                        addLiquidMass_(throatIdx, localDofIdxS0, -sinkMass);
                        removeBubbleVolume_(throatIdx, localDofIdxS0, sphericalVolume_(pd.radius)); // removing volume occupied by pre-existing bubble. The new sourceVolume is not in bubble form so we can ignore that.

                        cloud_->deactivateParticle(*existingParticle);
                        pd.remainingTime = 0.0;
                    }
                    else
                    {
                        std::cout << "[Throat " << throatIdx << "] " << "Updating bubble with new mass, new radius: " << pd.radius << "\n";              
                        pd.elementIdx = throatIdx;
                        pd.radius = bubbleRadius;
                        addBubbleVolume_(throatIdx, localDofIdxS0, sourceVolume); // adding source volume as bubble volume
                        addLiquidMass_(throatIdx, localDofIdxS0, -sinkMass);
                    }
                    updateGlobalBubblePosition_(*existingParticle, pd);
                    continue;
                }

                // Now we can atually add a new bubble.
                // check if the new bubble is too big to move away from the current pore body.
                // TODO: Add proper throat selection later.
                if (bubbleRadius >= throatRadius_(throatIdx) ) 
                {
                    std::cout << "[Throat " << throatIdx << "] " << "Too big source, dissolving directly.\n";
                    addGasMass_(throatIdx, localDofIdxS0, sourceMass);
                    addLiquidMass_(throatIdx, localDofIdxS0, -sinkMass);
                }

                // we can actually nucleate a new bubble, 
                else 
                {
                    auto& particle = cloud_->spawnParticle();

                    auto& pd = data_[particle.id()];
                    pd.elementIdx = throatIdx;
                    pd.s = 0.0;
                    pd.remainingTime = dt;
                    pd.radius = bubbleRadius;
                    updateGlobalBubblePosition_(particle, pd);
                    addBubbleVolume_(throatIdx, localDofIdxS0, sphericalVolume_(pd.radius));
                    addLiquidMass_(throatIdx, localDofIdxS0, -sinkMass);
                    std::cout << "[Throat " << throatIdx << "] " << "Spawned bubble with radius: " << pd.radius << "\n";

                    bubbleCounter_ ++;
                }
            }
        }
        else if (randomSource_){
            // random distribution for spawning a particle.
            std::bernoulli_distribution spawn(injectionProbability_);
            std::uniform_real_distribution<Scalar> bubbleRadiusDist(20e-6, 50e-6);

            for (const auto throatIdx : inletThroats_)
            {
                if (!spawn(rndGen_)) continue;
                if (isInvaded_(throatIdx)) continue;

                const auto localDofIdxS0 = findLocalDofIdxS0_(throatIdx);
                Scalar sn = 0.0, Vp = 0.0;
                std::tie(sn, Vp) = getPoreGasInfo_(throatIdx, localDofIdxS0);
                Scalar Rpore = sphericalRadius_(Vp); // assume spherical pore shape and get radius from volume.

                // Find existing bubbles within the pore-body                
                int found = 0;
                cloud_->forEachActiveParticle([&](auto& particle){
                    const auto id = particle.id();
                    auto& pd = data_[id];
                    if (pd.elementIdx != throatIdx) return;
                    if (!bubbleIsInPoreBody_(throatIdx, localDofIdxS0, pd, Rpore)) return;
                    ++found;
                });

                if (found != 0) continue;

                auto& particle = cloud_->spawnParticle();

                data_.resize(cloud_->size(false));
                auto& pd = data_[particle.id()];
                pd.elementIdx = throatIdx;
                pd.s = 0.0;
                pd.remainingTime = dt;
                pd.radius = bubbleRadiusDist(rndGen_);
                addBubbleVolume_(throatIdx, localDofIdxS0, sphericalVolume_(pd.radius));
                std::cout << "Added [RANDOM] bubble with radius: " << pd.radius << " in throat: " << throatIdx << ".\n";

                updateGlobalBubblePosition_(particle, pd);
                bubbleCounter_ ++;
            }
        }
    }

    void moveParticle_(Particle& particle, const Scalar dt)
    {
        auto& pd = data_[particle.id()];
        pd.remainingTime = dt;
        Scalar iteration = 0;            

        while (pd.remainingTime > 0.0 && pd.radius > 3e-6)
        {
            iteration += 1;
            if (iteration > 1)
                std::cout << "Moving bubbles iteration: " << iteration << ".\n";
            if (iteration == 3)
                multipleThroatJumpCounter_ ++;
            const auto throatIdx = pd.elementIdx;
            const Scalar L = throatLength_[throatIdx];

            // --- speed on this throat ---
            const Scalar speed = bubbleSpeedModel_(throatIdx, pd.radius);
            const Scalar dsdt = speed / L; // how much s advances per time

            // try to advance within remaining time
            const Scalar sInitial = pd.s;
            const Scalar ds = dsdt * pd.remainingTime; //how far the bubble can move in this step
            const Scalar sNew = sInitial + ds; // new bubble position in throat

            // If the bubble has moved from one half of the throat to the next, we need to move the bubble Volume from S0 to S1
            if (sInitial < 0.5 && sNew >= 0.5)
            {
                moveBubbleVolume_(throatIdx, findLocalDofIdxS0_(throatIdx), findLocalDofIdxS1_(throatIdx), sphericalVolume_(pd.radius));
                std::cout << "Moving bubble to new scv (S1) in throat "<< throatIdx << ".\n";
            } else if (sInitial >= 0.5 && sNew < 0.5)
            {
                moveBubbleVolume_(throatIdx, findLocalDofIdxS1_(throatIdx), findLocalDofIdxS0_(throatIdx), sphericalVolume_(pd.radius));
                std::cout << "Moving bubble to new scv (S0) in throat "<< throatIdx << ".\n";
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
            //calculate the distance moved in this throat
            const Scalar dsToEnd = (sNew >= 1.0) ? 1.0 - pd.s : pd.s; 
            const Scalar tToEnd = dsToEnd / dsdt;
            pd.remainingTime -= tToEnd;

            if (sNew >= 1.0) 
                pd.s = 1.0;
            else if (sNew <= 0.0)
                pd.s = 0.0;
            else
                throw std::runtime_error("Something strange happened with ending position of bubble.");

            // check if this is an outlet.
            const auto localDofIdx = (sNew >= 1.0) ? findLocalDofIdxS1_(throatIdx) : findLocalDofIdxS0_(throatIdx); // this has to be S1, since we now are at the end of the throat.

            if (isOutletThroat_[throatIdx] || (isInletThroat_[throatIdx] && pd.s == 0.0)) 
            {
                if (isOutletThroat_[throatIdx])
                    std::cout << "[Throat " << throatIdx << "] " << "Bubble exited domain at outlet.\n";
                else
                    std::cout << "[Throat " << throatIdx << "] " << "Bubble reached inlet again, dissolving.\n";

                removeBubbleVolume_(throatIdx, localDofIdx, sphericalVolume_(pd.radius)); 
                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            // figure out which pore we arrived at (using scvfs)
            const auto poreDofIdx = poreDofIdx_(throatIdx, localDofIdx); // this has to be S1, since we now are at the end of the throat.
            const auto next = pickNextThroat_(throatIdx, localDofIdx, poreDofIdx, pd.radius);
            if (!next)
            {
                // if there is no next pore-throat, we have met a dead end (or the top of the network)
                std::cout << "[Throat " << throatIdx << "] " << "Found no next throat - dissolved bubble in pore " << localDofIdx <<".\n";
                const Scalar mass = sphericalVolume_(pd.radius) * rhoG_;
                addGasMass_(throatIdx, localDofIdx, mass);
                removeBubbleVolume_(throatIdx, localDofIdx, sphericalVolume_(pd.radius));
                cloud_->deactivateParticle(particle);
                return;
            }

            // Moving bubble to next throat and start at s=0 (bubble volume was already moved)
            pd.elementIdx = *next;
            pd.s = 0.0;
            updateGlobalBubblePosition_(particle, pd);

            // loop continues with leftover remainingTime in the while loop
        }
    }

    std::optional<std::size_t>
    pickNextThroat_(std::size_t fromThroatIdx, std::size_t localDofIdx, std::size_t poreDofIdx, Scalar bubbleRadius) const
    {
        if (!rankedThroatsOfPore_)
            return std::nullopt;

        if (poreDofIdx >= rankedThroatsOfPore_->size())
            return std::nullopt;

        const auto& ranked = (*rankedThroatsOfPore_)[poreDofIdx];
        const auto& align  = (*rankedAlignOfPore_)[poreDofIdx];

        if (ranked.empty())
            throw std::runtime_error("NO RANKED THROATS FOUND!");

        // 1) dissolve if there is already a non-wetting phase saturation in pore body
        Scalar Sn, Vp;
        std::tie(Sn, Vp) = getPoreGasInfo_(fromThroatIdx, localDofIdx);
        if (Sn > 0.0) {
            std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << 
                    " has a nonwetting-saturation " << Sn << ".\n";
            return std::nullopt;
        }

        // 2) dissolve if ANY neighbor (including from) is invaded
        for (int throatIdx : ranked)
        {
            const auto tidx = static_cast<std::size_t>(throatIdx);
            if (isInvaded_(tidx))
            {
                std::cout << "[Throat " << fromThroatIdx << "] " << " pore "<< poreDofIdx << 
                            ", neighboring throat " << tidx << " is invaded.\n";
                return std::nullopt;
            }
        }

        // 3) none invaded and no saturation -> choose highest-ranked neighbor != from
        // TODO: add liquid flow.
        int totalThroats = 0;
        int throatTooSmall = 0;
        int fromThroat = 0;
        int notAligned = 0;
        for (std::size_t i = 0; i < ranked.size(); ++i)
        {
            ++ totalThroats;
            const auto tidx = static_cast<std::size_t>(ranked[i]);
            if (tidx == fromThroatIdx){
                ++ fromThroat;
                continue;
            }
            if (throatRadius_(tidx) <= bubbleRadius){
                ++ throatTooSmall;
                continue;
            }
            if (align[i] <= 1e-10) {
                ++ notAligned;
                continue;
            }
            std::cout << "[Throat " << fromThroatIdx << "] " << " bubble moved to throat "<< tidx << ".\n";
            return tidx;
        }

        // No eligible throats found
        std::cout << "[Throat " << fromThroatIdx << "]" << " No eligible throats connected to pore " << poreDofIdx << ".\n";
        if (totalThroats != (throatTooSmall + fromThroat + notAligned))
        {
            std::cout << "No eligible throat found. Total throats: " << totalThroats << 
                        ", throats accounted for: "<< (throatTooSmall + fromThroat + notAligned) << ".\n" <<
                        "\n" << "From throats: " <<  fromThroat <<  " too small throats: " <<  throatTooSmall <<
                        " not aligned: " <<  notAligned << ".\n";
            throw std::runtime_error("No eligible pore throat found.");
        }
        return std::nullopt;
    }

    bool bubbleIsInPoreBody_(std::size_t throatIdx, std::size_t localDofIdx, const ParticleData& pd, Scalar Rpore) const //TODO: can simplify by not passing Rpore to the function?
    {
        const Scalar L = throatLength_[throatIdx];

        // Which end of the throat is this pore?
        const auto localDofIdxS0 = findLocalDofIdxS0_(throatIdx);
        const auto localDofIdxS1 = findLocalDofIdxS1_(throatIdx);

        if (localDofIdxS0 == localDofIdx)
            return (pd.s * L) < Rpore; // bubble near s=0 end
        else if (localDofIdxS1 == localDofIdx)
            return ((1.0 - pd.s) * L) < Rpore; // bubble near s=1 end

        return false;
    }

    // TODO: review this logic...
    void mergeCloseBubbles_()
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

            // sort by s along the throat
            std::sort(ids.begin(), ids.end(),
                    [&](std::size_t a, std::size_t b){
                        return data_[a].s < data_[b].s;
                    });

            const Scalar L = throatLength_[throatIdx];

            // sweep; when a merge happens, re-check with previous neighbor
            std::size_t i = 0;
            while (i + 1 < ids.size())
            {
                const auto idA = ids[i];
                const auto idB = ids[i+1];

                // They might have been deactivated by an earlier merge in this loop
                // (cloud API doesn't expose isActive(id), so we just proceed and
                // ensure we only deactivate via the particle handle below.)
                auto& pdA = data_[idA];
                auto& pdB = data_[idB];

                // same throat by construction, but keep it safe
                if (pdA.elementIdx != throatIdx || pdB.elementIdx != throatIdx) { ++i; continue; }

                // TODO: could in principle have eIdxPrev also...

                // crossing / overtaking detection
                const bool crossed = (pdA.sPrev <= pdB.sPrev) && (pdA.s >= pdB.s);
                const Scalar distance = std::abs(pdA.s - pdB.s) * L;
                const bool contact = distance <= (pdA.radius + pdB.radius);
                if (!crossed && !contact) { ++i; continue; }

                // Choose survivor (keep the bigger bubble to minimize jitter)
                std::size_t keepId = idA;
                std::size_t killId = idB;
                if (pdB.radius > pdA.radius) { keepId = idB; killId = idA; }

                auto& keepPd = data_[keepId];
                auto& killPd = data_[killId];

                const Scalar Vk = sphericalVolume_(keepPd.radius);
                const Scalar Vd = sphericalVolume_(killPd.radius);
                const Scalar Vnew = Vk + Vd;

                // new radius from volume conservation
                keepPd.radius = sphericalRadius_(Vnew);

                // place merged bubble at volume-weighted position in s
                keepPd.s = (Vk*keepPd.s + Vd*killPd.s) / Vnew;

                // remainingTime: set the remainingTime from the volume-weighted values
                keepPd.remainingTime = (Vk * keepPd.remainingTime + Vd*killPd.remainingTime) / Vnew;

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

                std::cout << "Merged bubbles in throat " << throatIdx << ", contact: " << contact << ", crossed: " << crossed << ".\n";

                // Remove killed id from list and step back one position to catch chain merges
                ids.erase(ids.begin() + (keepId == idA ? (i+1) : i));
                if (i > 0) --i;
            }
        }
    }

    Scalar velocityHadamardRybczynski_(Scalar r) const
    {
        if (r <= 0.0) return 0.0;
        if (muL_ <= 0.0) return 0.0;

        const Scalar drho = rhoL_ - rhoG_; // buoyant rise only
        if (drho <= 0.0) return 0.0;

        const Scalar ratio = (muL_ + muG_) / (2.0*muL_ + 3.0*muG_);

        // terminal rise speed magnitude
        return (2.0/3.0) * (r*r * 9.81* drho / muL_) * ratio;
    }

    // Bubble speed model: background-water advection + buoyant HR contribution,
    // both reduced by bubble occupancy. Returns signed speed along throatDirUp_.
    Scalar bubbleSpeedModel_(std::size_t throatIdx, Scalar r_b) const
    {
        if (r_b <= 0.0)
            return 0.0;

        if (!getPorePressure_)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: getPorePressure_ callback not set");

        // ---- throat geometry ----
        const Scalar r_t = throatRadius_(throatIdx);   // inscribed radius
        if (r_t <= 0.0)
            return 0.0;

        const Scalar A_t = (2*r_t) * (2*r_t); // full throat area
        const Scalar L_t = throatLength_[throatIdx];

        if (A_t <= 0.0 || L_t <= 0.0)
            return 0.0;

        // ---- occupied throat volume fraction phi ----
        const Scalar L_b = bubbleLengthModel_(r_b, r_t);
        if (L_b <= 0.0)
            return 0.0;

        const Scalar V_b   = sphericalVolume_(r_b); // full bubble volume
        const Scalar V_occ = A_t * L_b;

        Scalar phi = V_b / V_occ;

        // ---- buoyancy model contribution ----
        static const Scalar bGravity = getParam<Scalar>("BubbleVelocityModel.BGravity", 6.41);
        const Scalar gScale = gAligned_[throatIdx] / 9.81;
        const Scalar uHR    = velocityHadamardRybczynski_(r_b) * gScale;
        const Scalar uBuoy  = std::pow(1.0 - phi, bGravity) * uHR;
        Scalar uTot = uBuoy;

        // ---- pressure-driven liquid velocity ----
        const bool useAdvection_ = getParam<bool>("BubbleVelocityModel.UseAdvection");
        if (useAdvection_)
        {
            // ---- fitted parameters for model, pressure driven flow ----
            static const Scalar velPYMax = getParam<Scalar>("BubbleVelocityModel.VelPYMax", 8.19);
            static const Scalar velPYMin = getParam<Scalar>("BubbleVelocityModel.VelPYMin", 2.52);
            static const Scalar velPB = getParam<Scalar>("BubbleVelocityModel.VelPB", 12.40);
            static const Scalar velPC = getParam<Scalar>("BubbleVelocityModel.VelPC", 0.46);
            
            // We define dp as p_down - p_up, so that a higher pressure at the bottom pushes the water in the same direction as the buoyancy with a positive velocity.
            const auto poreS0 = poreDofIdx_(throatIdx, findLocalDofIdxS0_(throatIdx)); // down end
            const auto hydrostaticPressure_ = rhoL_ * gAligned_[throatIdx] * L_t;
            const auto poreS1 = poreDofIdx_(throatIdx, findLocalDofIdxS1_(throatIdx)); // up end

            const auto [pressureWettingS0, pressureNonS0] = getPorePressure_(poreS0);
            const auto [pressureWettingS1, pressureNonS1] = getPorePressure_(poreS1);

            const Scalar dpW = (pressureWettingS0 - hydrostaticPressure_) - pressureWettingS1; // this is not entirely correct as we need to correct for the hydrostatic pressure

            // model setup
            const Scalar gij = (0.5623 * A_t * A_t) / (16.0 * muL_ * L_t);
            const Scalar uW  = gij * dpW / A_t;
            const Scalar qW = getThroatWaterFlux_(throatIdx);
            
            std::cout << "[Throat " << throatIdx 
                    << "] pS0 " << pressureWettingS0 
                    << ", pS1 " << pressureWettingS1 
                    << ", hydrostatic " << hydrostaticPressure_ 
                    << ", potential delta: " << dpW 
                    <<  ". Expected flux = " << gij * dpW << ", actual flux = " << qW << ".\n";

            const Scalar advModel = logistic_(phi, velPYMax, velPYMin, velPB, velPC);
            const Scalar uAdv = advModel * uW;
            uTot += uAdv;
        }

        std::cout << "[Velocity model] Bubble size: " << r_b
                  << ", phi: " << phi
                  << ", uAdv: " << uTot - uBuoy
                  << ", uBuoy: " << uBuoy
                  << ", uTot: " << uTot << ".\n";

        return uTot;
    }

    Scalar logistic_(Scalar phi, Scalar yMax, Scalar yMin, Scalar B, Scalar C) const
    {
        phi = std::clamp(phi, Scalar(0.0), Scalar(1.0));
        Scalar z = B * (phi - C);
        z = std::clamp(z, Scalar(-700.0), Scalar(700.0));
        return yMin + (yMax - yMin) / (1.0 + std::exp(z));
    }

    Scalar bubbleLengthModel_(Scalar rBubble, Scalar throatRadius) const
    {
        if (rBubble <= 0.0 || throatRadius <= 0.0)
            return 0.0;

        const Scalar rr = rBubble / throatRadius;
        const Scalar factor = 3.131783 - 3.398290*rr + 2.239250*rr*rr;
        return factor * rBubble;
    }

    void initializeData_()
    {
        // pool of inactive particles
        const auto poolSize = getParam<std::size_t>("Particles.TotalParticles", 1000);
        cloud_->resize(poolSize);
        data_.resize(poolSize);

        // setup throat orientations and inlets/outlets
        initializeThroatOrientation_();
        initializeThroatConnectivity_();
        initializeInletsOutlets_();
    }

    void initializeThroatOrientation_()
    {
        const auto& gv = gridGeometry1D_->gridView();
        const auto numElems = gv.size(0);

        throatDirUp_.assign(numElems, GlobalPosition(0.0));
        throatX0_.assign(numElems, GlobalPosition(0.0));
        throatLength_.assign(numElems, 0.0);
        gAligned_.assign(numElems, 0.0);

        for (const auto& element : elements(gv))
        {
            const auto throatIdx = gridGeometry1D_->elementMapper().index(element);
            const auto geom = element.geometry();

            const auto c0 = geom.corner(0);
            const auto c1 = geom.corner(1);

            GlobalPosition t = c1 - c0;
            const Scalar L = t.two_norm();
            throatLength_[throatIdx] = L;

            if (L < 1e-16)
                std::cout << "VERY short throat detected!\n";

            GlobalPosition tHat = t;
            tHat /= L; // unit

            // buoyancy direction at midpoint (opposite gravity)
            const auto mid = (c0 + c1) * 0.5;
            GlobalPosition buoy = gravity_(mid);
            buoy *= -1.0;

            // orient tHat so it points "up" (along buoyancy)
            if (buoy * tHat < 0.0)
                tHat *= -1.0;

            throatDirUp_[throatIdx] = tHat;

            // choose x0 so that s=0 is the "down" end consistent with tHat
            // (smaller projection onto tHat is "down")
            const Scalar p0 = c0 * tHat;
            const Scalar p1 = c1 * tHat;
            throatX0_[throatIdx] = (p0 <= p1) ? c0 : c1;

            // component of buoyancy along the throat direction (m/s^2 if gravity_ is m/s^2)
            gAligned_[throatIdx] = buoy * tHat; // >= 0 by construction (unless buoy ~ 0)
        }
    }

    void initializeInletsOutlets_()
    {
        const auto& gv = gridGeometry1D_->gridView();

        isOutletThroat_.assign(gv.size(0), false);
        isInletThroat_.assign(gv.size(0), false);
        inletThroats_.clear();
        int outlets = 0;

        for (const auto& element : elements(gv))
        {
            const auto throatIdx = gridGeometry1D_->elementMapper().index(element);

            const auto poreS0 = poreDofIdx_(throatIdx, findLocalDofIdxS0_(throatIdx));
            const auto poreS1 = poreDofIdx_(throatIdx, findLocalDofIdxS1_(throatIdx));

            if (gridGeometry1D_->poreLabel(poreS1) == 6)
            {
                isOutletThroat_[throatIdx] = true;
                ++outlets;
            }
            else if (gridGeometry1D_->poreLabel(poreS0) == 4)
            {
                const auto poreDofIdx = poreS0;
                if (!rankedThroatsOfPore_ || poreDofIdx >= rankedThroatsOfPore_->size()) continue;

                const auto& ranked = (*rankedThroatsOfPore_)[poreDofIdx];
                if (ranked.empty()) continue;

                if (static_cast<std::size_t>(ranked.front()) == throatIdx)
                {
                    inletThroats_.push_back(throatIdx);
                    isInletThroat_[throatIdx] = true;
                }
            }
        }

        std::cout << "[Particles] Inlet throats: " << inletThroats_.size() << ", outlets: " << outlets << "\n";
    }

    void initializeThroatConnectivity_()
    {
        const auto& gv = gridGeometry1D_->gridView();
        const auto numElems = gv.size(0);

        localDofIdxS0S1OfThroat_.assign(numElems, {0, 1});
        poreDofIdxS0S1OfThroat_.assign(numElems, {0, 0});

        for (const auto& element : elements(gv))
        {
            const auto throatIdx = gridGeometry1D_->elementMapper().index(element);

            auto fvGeometry = localView(*gridGeometry1D_);
            fvGeometry.bind(element);

            const auto& dirUp = throatDirUp_[throatIdx];
            const auto& x0    = throatX0_[throatIdx];

            bool first = true;
            Scalar tMin = 0.0, tMax = 0.0;
            std::size_t localS0 = 0, localS1 = 0;
            std::size_t poreS0 = 0, poreS1 = 0;

            for (const auto& scv : scvs(fvGeometry))
            {
                const Scalar t = (scv.center() - x0) * dirUp;
                if (first)
                {
                    first = false;
                    tMin = tMax = t;
                    localS0 = localS1 = scv.localDofIndex();
                    poreS0  = poreS1  = scv.dofIndex();
                }
                else
                {
                    if (t < tMin) { tMin = t; localS0 = scv.localDofIndex(); poreS0 = scv.dofIndex(); }
                    if (t > tMax) { tMax = t; localS1 = scv.localDofIndex(); poreS1 = scv.dofIndex(); }
                }
            }

            localDofIdxS0S1OfThroat_[throatIdx] = {localS0, localS1};
            poreDofIdxS0S1OfThroat_[throatIdx]  = {poreS0, poreS1};
        }
    }

    std::size_t findLocalDofIdxS0_(std::size_t throatIdx) const
    { return localDofIdxS0S1OfThroat_[throatIdx][0]; }

    std::size_t findLocalDofIdxS1_(std::size_t throatIdx) const
    { return localDofIdxS0S1OfThroat_[throatIdx][1]; }

    std::size_t poreDofIdx_(std::size_t throatIdx, std::size_t localDofIdx) const
    {
        const auto localS0 = localDofIdxS0S1OfThroat_[throatIdx][0];
        const auto localS1 = localDofIdxS0S1OfThroat_[throatIdx][1];

        if (localDofIdx == localS0) return poreDofIdxS0S1OfThroat_[throatIdx][0];
        if (localDofIdx == localS1) return poreDofIdxS0S1OfThroat_[throatIdx][1];

        DUNE_THROW(Dune::InvalidStateException,
                "ParticleAlgorithm::poreDofIdx_(): invalid localDofIdx");
    }

    void updateGlobalBubblePosition_(Particle& particle, const ParticleData& pd) const
    {
        const auto throatIdx = pd.elementIdx;
        const Scalar L = throatLength_[throatIdx];

        GlobalPosition x = throatX0_[throatIdx];
        x.axpy(pd.s * L, throatDirUp_[throatIdx]); // x = x0 + (s*L)*dirUp
        particle.setPosition(x);
    }

    Scalar throatRadius_(std::size_t throatIdx) const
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

    Scalar sphericalRadius_(Scalar V) const { return std::cbrt((3.0 * V) / (4.0 * M_PI)); }

    Scalar sphericalVolume_(Scalar r) const { return (4.0/3.0) * M_PI * r*r*r; }

private:
    Scalar muL_, muG_, rhoL_, rhoG_;
    std::shared_ptr<const GG1D> gridGeometry1D_;
    std::vector<GlobalPosition> throatDirUp_;   // throat direction
    std::vector<GlobalPosition> throatX0_;      // point for s=0 ("down" end)
    std::vector<Scalar> throatLength_;          // L
    std::vector<Scalar> gAligned_;              // buoyancy component along dirUp (m/s^2)
    std::vector<std::size_t> inletThroats_;
    std::vector<bool> isOutletThroat_, isInletThroat_;
    std::vector<ParticleData> data_;
    std::shared_ptr<Cloud> cloud_;
    std::vector<std::array<std::size_t, 2>> localDofIdxS0S1OfThroat_, poreDofIdxS0S1OfThroat_;
    AddGasMassCallback addGasMass_;
    AddLiquidMassCallback addLiquidMass_;
    InvadedCallback isInvaded_;
    PoreGasInfoCallback getPoreGasInfo_;
    AddBubbleVolumeCallback addBubbleVolume_;
    RemoveBubbleVolumeCallback removeBubbleVolume_;
    MoveBubbleVolumeCallback moveBubbleVolume_;
    ThroatWaterFluxCallback getThroatWaterFlux_;
    GravityFunction gravity_;
    bool doActivateParticlesAtInlet_ = true;
    Scalar injectionProbability_;
    Scalar alpha_, beta_;
    std::shared_ptr<const SpatialParams> spatialParams_;
    const ThroatRanking* rankedThroatsOfPore_ = nullptr;
    const AlignRanking* rankedAlignOfPore_ = nullptr;
    mutable std::mt19937 rndGen_;
    bool randomSource_, singleInjection_;
    Scalar oxygenFlux_, clSurfaceArea_, sourceDensity_, reactionRatio_;                   // q [kg/(m^3 s)]
    int bubbleCounter_, multipleThroatJumpCounter_;
    PorePressureCallback getPorePressure_;

};

} // end namespace Dumux

#endif