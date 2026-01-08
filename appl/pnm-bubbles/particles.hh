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

    using DissolveCallback = std::function<void(std::size_t poreDofIdx, Scalar mGasKg)>;
    using InvadedCallback = std::function<bool(std::size_t throatElementIdx)>;
    using PoreGasInfoCallback = std::function<std::tuple<Scalar, Scalar>(std::size_t poreDofIdx)>;

    using GravityFunction = std::function<GlobalPosition(const GlobalPosition&)>;
    using ThroatRanking = std::vector<std::vector<int>>;
    using AlignRanking  = std::vector<std::vector<Scalar>>;

    // values stored for each particle
    struct ParticleData
    {
        std::size_t elementIdx; // in which element this particle is
        double s;              // 0..1 along throat, in buoyancy direction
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
    {
        alpha_ = getParam<Scalar>("Particles.Alpha", 0.85);
        beta_  = getParam<Scalar>("Particles.Beta", 3.2);
        doActivateParticlesAtInlet_ = getParam<bool>("Particles.ActivateParticlesAtInlet", true);
        injectionProbability_ = getParam<Scalar>("Particles.InjectionProbability", 0.50);
        muL_  = getParam<Scalar>("Problem.LiquidViscosity", 4.656e-4);  // wetting liquid [Pa s]
        muG_  = getParam<Scalar>("Problem.GasViscosity", 2.253e-5);    // gas [Pa s]
        rhoL_ = getParam<Scalar>("Problem.LiquidDensity", 983.19);    // wetting liquid [kg/m^3]
        rhoG_ = getParam<Scalar>("Problem.GasDensity", 1.156);       // gas [kg/m^3]
        equilibriumConcentration_ = getParam<Scalar>("Problem.EquilirbiumConcentration", 0.855); // gas [mol/m^3]
        surfaceTension_ = getParam<Scalar>("SpatialParams.SurfaceTension", 0.0725);

        oxygenFlux_ = getParam<Scalar>("Problem.OxygenFlux", 1e-3); // [kg/m²s]
        clSurfaceArea_ = getParam<Scalar>("Problem.ClSurfaceArea", 1e-7); // [m²]
        bubbleSource_ = getParam<bool>("Problem.BubbleSource", false);
        randomSource_ = getParam<bool>("Problem.RandomSource", false);

        initializeData_();
    }
    // run is more of a "step" where we iterate one dt.
    void run(const double dt)
    {
        data_.resize(cloud_->size(false));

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

    void setDissolveCallback(DissolveCallback cb) { dissolveBubble_ = std::move(cb); }
    void setInvadedCallback(InvadedCallback f) { isInvaded_ = std::move(f); }
    void setGetPoreGasInfoCallback(PoreGasInfoCallback cb) { getPoreGasInfo_ = std::move(cb); }

    std::shared_ptr<const Cloud> cloud() const { return cloud_; }
    const std::vector<ParticleData>& data() const { return data_; }

    void updateInletSourceDistribution()
    {
        if (!getPoreGasInfo_)
            DUNE_THROW(Dune::Exception, "ParticleAlgorithm: getPoreGasInfo_ callback not set");

        inletPores_.clear();
        inletPoreVolumes_.clear();
        std::unordered_set<std::size_t> seen;

        for (auto throatIdx : inletThroats_)
        {
            const auto poreDofIdx = findPoreBodyAtS0_(throatIdx);
            if (!seen.insert(poreDofIdx).second) continue;

            Scalar sn=0.0, Vp=0.0;
            std::tie(sn, Vp) = getPoreGasInfo_(poreDofIdx);
            inletPores_.push_back(poreDofIdx);
            inletPoreVolumes_.push_back(Vp);
        }

        const Scalar mDotTot = oxygenFlux_ * clSurfaceArea_;
        Scalar Vsum = 0.0;
        for (auto Vp : inletPoreVolumes_) Vsum += Vp;

        sourceDensity_ = (Vsum > 0.0) ? (mDotTot / Vsum) : 0.0;

        std::cout << "Bubble inlet pores: " << inletPores_.size()
                << ", Vsum=" << Vsum << " [m^3]"
                << ", total source=" << mDotTot << " [kg/s]"
                << ", sourceDensity=" << sourceDensity_ << " [kg/m^3s]\n";
    }

    int bubbleCounter() const { return bubbleCounter_; }

private:
    // spawn particles at the inlet during the current dt step
    void activateParticlesAtInlet(const Scalar dt)
    {
        if (inletThroats_.empty())        
        {
            std::cout <<"ERROR NO INLET THROATS!\n";    
            return;
        }

        if (cloud_->size(true) >= cloud_->size(false))
        {
            std::cout <<"ERROR PARTICLE POOL IS FULLL!\n";
            return;
        }

        if (bubbleSource_)
        {
            for (const auto throatIdx : inletThroats_)
            {
                const auto poreIdxS0 = findPoreBodyAtS0_(throatIdx);

                Scalar sn = 0.0, Vp = 0.0;
                std::tie(sn, Vp) = getPoreGasInfo_(poreIdxS0);
                Scalar Rpore = sphericalRadius_(Vp); // assume spherical pore shape and get radius from volume.

                // nucleation theory
                constexpr Scalar gasConstant = 8.31446261815324; // m^3 Pa /K mol
                constexpr Scalar pressure = 100000.0; // 1bar in Pa
                constexpr Scalar temperature = 333.15; // K
                constexpr Scalar molarDensity = pressure/(gasConstant*temperature); // mol/m^3

                Scalar saturation = sn* molarDensity ; // mol/m^3  molar density of gas in total pore volume
                Scalar superSaturation = saturation/equilibriumConcentration_; // dimensionless supersaturation
                Scalar criticalRadius = 2*surfaceTension_ / (pressure * (superSaturation-1));

                // existing gas and new source mass
                const Scalar sourceMass = dt * sourceDensity_ * Vp; // kg 
                Scalar molarMassOyxgen = 0.032; // kg/mol
                Scalar availableDissolvedGasMassDensity = (saturation - equilibriumConcentration_) * molarMassOyxgen ; // kg/m^3
                Scalar availableDissolvedGasMass = availableDissolvedGasMassDensity * Vp ; // kg

                // calculate the bubble radius based on the available gas in the pore.
                Scalar availableGasVolume = (availableDissolvedGasMass + sourceMass) / rhoG_; //m^3
                Scalar bubbleRadius = sphericalRadius_(availableGasVolume);

                // If the throat is already invaded, we add the gas directly in the gas phase.
                if (isInvaded_(throatIdx))
                {
                    std::cout << "[" << throatIdx << "] " << "Throat already invaded, dissolving source directly.\n";
                    dissolveBubble_(poreIdxS0, sourceMass);
                    const auto poreIdxS1 = findPoreBodyAtS1_(throatIdx);

                    // iterate over all bubbles, if they are in the invaded throat, we dissolve them.
                    cloud_->forEachActiveParticle([&](auto& particle){
                        const auto id = particle.id();
                        auto& pd = data_[id];
                        if (pd.elementIdx != throatIdx) return;
                        
                        Scalar bubbleGasMass = (sphericalVolume_(pd.radius) * rhoG_);
                        if (pd.s <= 0.5) {
                            std::cout << "[" << throatIdx << "] " << "Found bubble in invaded throat, dissolving it in pore "<< poreIdxS0 << ".\n";
                            dissolveBubble_(poreIdxS0, bubbleGasMass);
                        } 
                        else {
                            std::cout << "[" << throatIdx << "] " << "Found bubble in invaded throat, dissolving it in pore "<< poreIdxS1 << ".\n";
                            dissolveBubble_(poreIdxS1, bubbleGasMass);  
                        }
                        cloud_->deactivateParticle(particle);
                        pd.remainingTime = 0.0;
                    });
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
                    if (!bubbleIsInPoreBody_(poreIdxS0, throatIdx, pd, Rpore)) return;
                    ++found;
                    if (found == 1) { existingParticle = &particle; existingBubbleId = id; }
                });
                if (found > 1) std::cout << "WARNING: " << found << " bubbles in pore-body region\n";

                // Bubble already exist, add the gas directly to the existing bubble.
                if (existingParticle && existingBubbleId)
                {
                    auto& pd = data_[*existingBubbleId];
                    availableGasVolume += sphericalVolume_(pd.radius);
                    bubbleRadius = sphericalRadius_(availableGasVolume);

                    if (bubbleRadius < 1e-5)
                    {
                        std::cout << "[" << throatIdx << "] " << "ERROR, there should never exist such a small bubble...\n";
                        // std::cout << "Existing bubble radius: " << pd.radius << ", new radius: " << bubbleRadius << ".\n";
                        // dissolve the source gas and pre-existing bubble
                        Scalar bubbleGasMass = (sphericalVolume_(pd.radius) * rhoG_) + sourceMass;
                        dissolveBubble_(poreIdxS0, bubbleGasMass);
                        cloud_->deactivateParticle(*existingParticle);
                        pd.remainingTime = 0.0;
                    }
                    else if (bubbleRadius >= throatRadius_(throatIdx))
                    {
                        std::cout << "[" << throatIdx << "] " << "New gas supplied to bubble made it too big\n";
                        // dissolve the source gas and pre-existing bubble
                        Scalar bubbleGasMass = (sphericalVolume_(pd.radius) * rhoG_) + sourceMass;
                        dissolveBubble_(poreIdxS0, bubbleGasMass);
                        cloud_->deactivateParticle(*existingParticle);
                        pd.remainingTime = 0.0;
                    }
                    else
                    {
                        pd.elementIdx = throatIdx;
                        pd.radius = bubbleRadius;
                        std::cout << "[" << throatIdx << "] " << "Updating bubble with new mass, new radius: " << pd.radius << "\n";
                        dissolveBubble_(poreIdxS0, -availableDissolvedGasMass); //TODO: maybe bugged
                    }
                    updateGlobalBubblePosition_(*existingParticle, pd);
                    continue;
                }

                // if the bubble is smaller than the critical radius, we can not nucleate a bubble.
                if (bubbleRadius <= criticalRadius){
                    std::cout << "[" << throatIdx << "] " << "Bubble radius smaller than critical radius. Adding gas directly.\n";
                    dissolveBubble_(poreIdxS0, sourceMass);
                    continue;
                }
                
                // Normal bubble gas injection (no pre-existing bubbles and not invaded)
                if (bubbleRadius < 1e-5)
                {
                    std::cout << "[" << throatIdx << "] " << "Too little gas to nucleate, dissolving directly.\n";
                    dissolveBubble_(poreIdxS0, sourceMass);
                }

                // TODO: Add proper throat selection later.
                else if (bubbleRadius >= throatRadius_(throatIdx) )
                {
                    std::cout << "[" << throatIdx << "] " << "Too big source, dissolving directly.\n";
                    dissolveBubble_(poreIdxS0, sourceMass);
                }

                // TODO: Check that this does not happen, I think this is just a failsafe check....
                else if (superSaturation < 1) 
                {
                    std::cout << "ERROR Can't nucleate bubble without supersaturation! Dissolving directly.\n";
                    std::cout << "SuperSaturation: " << superSaturation << ", saturation: " << saturation << "bubble radius " << bubbleRadius << ".\n";
                    dissolveBubble_(poreIdxS0, sourceMass);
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
                    std::cout << "[" << throatIdx << "] " << "Spawned bubble with radius: " << pd.radius << "\n";

                    bubbleCounter_ ++;
                    // consume the existing gas which is in the pore-body
                    dissolveBubble_(poreIdxS0, -availableDissolvedGasMass); // consume from pore inventory
                }
            }
        }
        else if (randomSource_){
            // random distribution for spawning a particle.
            std::bernoulli_distribution spawn(injectionProbability_);
            std::uniform_real_distribution<Scalar> bubbleRadiusDist(25e-6, 60e-6);

            for (const auto throatIdx : inletThroats_)
            {
                if (!spawn(rndGen_)) continue;

                auto& particle = cloud_->spawnParticle();

                data_.resize(cloud_->size(false));
                auto& pd = data_[particle.id()];
                pd.elementIdx = throatIdx;
                pd.s = 0.0;
                pd.remainingTime = dt;
                pd.radius = bubbleRadiusDist(rndGen_);
                std::cout << "Added [RANDOM] bubble with radius: " << pd.radius << "\n";

                updateGlobalBubblePosition_(particle, pd);
            }
            doActivateParticlesAtInlet_ = false;
        }
        else 
        {
            // not using bubble or random source.
            doActivateParticlesAtInlet_ = false;
        }
    }

    void moveParticle_(Particle& particle, const Scalar dt)
    {
        auto& pd = data_[particle.id()];
        pd.remainingTime = dt;

        while (pd.remainingTime > 0.0)
        {
            const auto throatIdx = pd.elementIdx;
            const Scalar L = throatLength_[throatIdx]; // lookup: throat length
            const Scalar gAlong = gAligned_[throatIdx]/9.81; // lookup: buoyancy component along throat

            // --- speed on this throat ---
            const Scalar vHR = velocityHadamardRybczynski_(pd.radius);
            const Scalar A_p = M_PI * pd.radius * pd.radius;
            const Scalar A_t = std::max<Scalar>(throatArea_(throatIdx), 1e-30);
            Scalar constriction = 1.0 - std::pow(A_p / A_t, beta_);
            const Scalar speed = std::max<Scalar>(std::abs(alpha_ * constriction * vHR * gAlong), 1e-30);

            // how much s advances per time
            const Scalar dsdt = speed / L;

            // try to advance within remaining time
            const Scalar ds = dsdt * pd.remainingTime;
            const Scalar sNew = pd.s + ds;

            if (sNew < 1.0)
            {
                pd.s = sNew;
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            // we have reached the end of the throat, check if this is an outlet.
            // TODO: maybe bubble exit can be done more visually elegant than currently??
            if (isOutletThroat_[throatIdx]) 
            {
                std::cout << "[" << throatIdx << "] " << "Bubble exited domain.\n";
                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                updateGlobalBubblePosition_(particle, pd);
                return;
            }

            // we reach the pore at s=1 during this remainingTime
            const Scalar dsToEnd = 1.0 - pd.s;
            const Scalar tToEnd = dsToEnd / dsdt;
            pd.remainingTime -= tToEnd;
            pd.s = 1.0;

            // figure out which pore we arrived at (using scvfs)
            const auto poreDofIdx = findPoreBodyAtS1_(throatIdx);
            const auto next = pickNextThroat_(poreDofIdx, throatIdx, pd.radius);
            if (!next)
            {
                // dissolving bubble in current throat
                std::cout << "[" << throatIdx << "] " << "Found no next throat - dissolved bubble.\n";
                const Scalar mass = sphericalVolume_(pd.radius) * rhoG_;
                dissolveBubble_(poreDofIdx, mass);
                cloud_->deactivateParticle(particle);
                return;
            }

            // switch throat and start at s=0
            // TODO: WE NEED TO MOVE THE REMAINING AMOUNT WHEN WE GET HERE??
            pd.elementIdx = *next;
            pd.s = 0.0;
            updateGlobalBubblePosition_(particle, pd);

            // loop continues with leftover remainingTime
        }
    }

    std::optional<std::size_t>
    pickNextThroat_(std::size_t poreDofIdx, std::size_t fromThroatIdx, Scalar bubbleRadius) const
    {
        if (!rankedThroatsOfPore_)
            return std::nullopt;

        if (poreDofIdx >= rankedThroatsOfPore_->size())
            return std::nullopt;

        const auto& ranked = (*rankedThroatsOfPore_)[poreDofIdx];
        const auto& align  = (*rankedAlignOfPore_)[poreDofIdx];

        if (ranked.empty())
        {
            std::cout << "ERROR No ranked throats.\n";
            return std::nullopt;
        }

        // 1) dissolve if ANY neighbor (including from) is invaded
        for (int throatIdx : ranked)
        {
            const auto tidx = static_cast<std::size_t>(throatIdx);
            if (isInvaded_(tidx))
            {
                std::cout << "[" << fromThroatIdx << "] " << " dissolving bubble, pore"<< poreDofIdx << " invaded.\n";
                return std::nullopt;
            }
        }

        // 2) none invaded -> choose highest-ranked neighbor != from
        for (std::size_t i = 0; i < ranked.size(); ++i)
        {
            const auto tidx = static_cast<std::size_t>(ranked[i]);
            if (tidx == fromThroatIdx) continue;
            if (throatRadius_(tidx) <= bubbleRadius) continue;
            if (align[i] <= 1e-10) continue;  // enforcing buoyancy direction
            std::cout << "[" << fromThroatIdx << "] " << " bubble moved to throat"<< tidx << ".\n";
            return tidx;
        }

        // only neighbor was fromThroatIdx
        std::cout << "[" << fromThroatIdx << "] " << " bubble met dead end, dissolving in pore "<< poreDofIdx << ".\n";
        return std::nullopt;
    }

    bool bubbleIsInPoreBody_(std::size_t poreIdx, std::size_t throatIdx, const ParticleData& pd, Scalar Rpore) const
    {
        const Scalar L = throatLength_[throatIdx];

        // Which end of the throat is this pore?
        const auto p0 = findPoreBodyAtS0_(throatIdx);
        const auto p1 = findPoreBodyAtS1_(throatIdx);

        if (p0 == poreIdx) {
            // bubble near s=0 end
            return (pd.s * L) <= Rpore;
        }
        else if (p1 == poreIdx) {
            // bubble near s=1 end
            return ((1.0 - pd.s) * L) <= Rpore;
        }

        return false;
    }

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

                const Scalar dx = std::abs(pdA.s - pdB.s) * L;
                const Scalar contact = pdA.radius + pdB.radius;

                if (dx > contact) { ++i; continue; }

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
                keepPd.s = (Vk*keepPd.s + Vd*killPd.s) / std::max<Scalar>(Vnew, 1e-30);

                // remainingTime: keep whatever your mover expects; safest is "max" or "min".
                // Here: keep the larger leftover (doesn't matter much since run() resets it each step anyway)
                keepPd.remainingTime = std::max(keepPd.remainingTime, killPd.remainingTime);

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

                std::cout << "Merged bubbles in throat " << throatIdx <<".\n";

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

    void initializeData_()
    {
        // pool of inactive particles
        const auto poolSize = getParam<std::size_t>("Particles.TotalParticles", 1000);
        cloud_->resize(poolSize);
        data_.resize(poolSize);

        // setup throat orientations and inlets/outlets
        initializeThroatOrientation_();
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
        inletThroats_.clear();

        int inlets = 0;
        int outlets = 0;

        for (const auto& element : elements(gv))
        {
            const auto throatIdx = gridGeometry1D_->elementMapper().index(element);

            const auto pDown = findPoreBodyAtS0_(throatIdx);
            const auto pUp   = findPoreBodyAtS1_(throatIdx);

            if (gridGeometry1D_->poreLabel(pUp) == 6)
            {
                isOutletThroat_[throatIdx] = true;
                ++outlets;
            }
            else if (gridGeometry1D_->poreLabel(pDown) == 4)
            {
                const auto poreDofIdx = pDown;
                if (!rankedThroatsOfPore_ || poreDofIdx >= rankedThroatsOfPore_->size())
                    continue;

                const auto& ranked = (*rankedThroatsOfPore_)[poreDofIdx];
                if (ranked.empty()) continue;

                if (static_cast<std::size_t>(ranked.front()) == throatIdx)
                {
                    inletThroats_.push_back(throatIdx);
                    ++inlets;
                }
            }
        }

        std::cout << "[Particles] Inlet throats: " << inletThroats_.size()
                << ", outlets: " << outlets << "\n";
    }

    std::size_t findPoreBodyAtS0_(std::size_t throatIdx) const
    {
        const auto& elem = gridGeometry1D_->element(throatIdx);
        const auto geom = elem.geometry();

        // buoyancy direction at mid
        auto gmid = gravity_((geom.corner(0) + geom.corner(1)) * 0.5);
        GlobalPosition buoy = gmid; buoy *= -1.0;

        auto fvGeometry = localView(*gridGeometry1D_);
        fvGeometry.bind(elem);

        // find the SCV (pore) whose center is highest along buoyancy
        bool first = true;
        Scalar bestProj = 0.0;
        std::size_t bestPore = 0;

        for (const auto& scv : scvs(fvGeometry))
        {
            const Scalar proj = scv.center() * buoy;
            if (first || proj < bestProj)
            {
                first = false;
                bestProj = proj;
                bestPore = scv.dofIndex();
            }
        }

        return bestPore;
    }

    std::size_t findPoreBodyAtS1_(std::size_t throatIdx) const
    {
        const auto& elem = gridGeometry1D_->element(throatIdx);
        const auto geom = elem.geometry();

        // buoyancy direction at mid
        auto gmid = gravity_((geom.corner(0) + geom.corner(1)) * 0.5);
        GlobalPosition buoy = gmid; buoy *= -1.0;

        auto fvGeometry = localView(*gridGeometry1D_);
        fvGeometry.bind(elem);

        // find the SCV (pore) whose center is highest along buoyancy
        bool first = true;
        Scalar bestProj = 0.0;
        std::size_t bestPore = 0;

        for (const auto& scv : scvs(fvGeometry))
        {
            const Scalar proj = scv.center() * buoy;
            if (first || proj > bestProj)
            {
                first = false;
                bestProj = proj;
                bestPore = scv.dofIndex();
            }
        }

        return bestPore;
    }

    void updateGlobalBubblePosition_(Particle& particle, const ParticleData& pd) const
    {
        const auto throatIdx = pd.elementIdx;
        const Scalar L = throatLength_[throatIdx];

        GlobalPosition x = throatX0_[throatIdx];
        x.axpy(pd.s * L, throatDirUp_[throatIdx]); // x = x0 + (s*L)*dirUp
        particle.setPosition(x);
    }

    Scalar throatArea_(std::size_t throatIdx) const
    {
        const auto& element = gridGeometry1D_->element(throatIdx);

        // If your spatial params implement throatCrossSectionalArea, prefer it:
        // BUT it needs elemVolVars. If you don't have vol vars here, use the
        // radius interface only if your implementation ignores elemVolVars.

        // Minimal hack (works if your SpatialParams implementation does NOT actually
        // use elemVolVars for throat geometry):
        struct DummyElemVolVars {} dummy;

        const Scalar r = spatialParams_->throatInscribedRadius(element, dummy);
        return M_PI * r * r;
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
    Scalar muL_, muG_, rhoL_, rhoG_, equilibriumConcentration_, surfaceTension_;
    std::shared_ptr<const GG1D> gridGeometry1D_;
    std::vector<GlobalPosition> throatDirUp_;   // throat direction
    std::vector<GlobalPosition> throatX0_;      // point for s=0 ("down" end)
    std::vector<Scalar> throatLength_;          // L
    std::vector<Scalar> gAligned_;              // buoyancy component along dirUp (m/s^2)
    std::vector<std::size_t> inletThroats_;
    std::vector<bool> isOutletThroat_;
    std::vector<ParticleData> data_;
    std::shared_ptr<Cloud> cloud_;
    DissolveCallback dissolveBubble_;
    InvadedCallback isInvaded_;
    PoreGasInfoCallback getPoreGasInfo_;
    GravityFunction gravity_;
    bool doActivateParticlesAtInlet_ = true;
    Scalar injectionProbability_;
    Scalar alpha_, beta_;
    std::shared_ptr<const SpatialParams> spatialParams_;
    const ThroatRanking* rankedThroatsOfPore_ = nullptr;
    const AlignRanking* rankedAlignOfPore_ = nullptr;
    mutable std::mt19937 rndGen_;
    bool bubbleSource_, randomSource_;
    Scalar oxygenFlux_, clSurfaceArea_;
    std::vector<std::size_t> inletPores_;     // unique pore dof indices at bottom
    std::vector<Scalar> inletPoreVolumes_;    // corresponding Vp
    Scalar sourceDensity_;                   // q [kg/(m^3 s)]
    int bubbleCounter_;
};

} // end namespace Dumux

#endif