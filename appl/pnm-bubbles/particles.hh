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

#include <dumux/geometry/intersectspointgeometry.hh>
#include <dumux/geometry/distance.hh>

#include <dumux/particles/particle.hh>
#include <dumux/particles/simpleparticlecloud.hh>
#include <dumux/io/particles/writer.hh>

namespace Dumux {

template<class GG1D, class SpatialParams>
class ParticleAlgorithm
{
    using Particle = Dumux::Particles::Particle<3>;
    using Cloud = Dumux::Particles::SimpleParticleCloud<Particle>;
    using GlobalPosition = Particle::GlobalPosition;
    using Scalar = double;

    using GridView = typename GG1D::GridView;
    using GravityFunction = std::function<GlobalPosition(const GlobalPosition&)>;
    using ThroatRanking = std::vector<std::vector<int>>;

    using FVElementGeometry = typename GG1D::LocalView;
    using SubControlVolume  = typename FVElementGeometry::SubControlVolume;

    // values stored for each particle
    struct ParticleData
    {
        std::size_t elementIdx; // in which element this particle is
        double s;              // 0..1 along throat, in buoyancy direction
        double remainingTime; // at which time the particle lives
        double radius; // radius of the bubble
    };

    // values stored for each inlet
    struct Inlet
    {
        std::size_t elementIdx;
        GlobalPosition position;
    };

    // types of faces within a pore-body, we categorize all facesas inflow/outlow
    // depending on gravity orientation
    enum class FaceType1D { outflow, inflow, none };

    public:
    ParticleAlgorithm(std::shared_ptr<const GG1D> gg,
                    std::shared_ptr<const SpatialParams> spatialParams,
                    GravityFunction gravity,
                    const ThroatRanking& rankedThroats)
    : gridGeometry1D_(std::move(gg))
    , cloud_(std::make_shared<Cloud>())
    , gravity_(std::move(gravity))
    , spatialParams_(std::move(spatialParams))
    , rankedThroatsOfPore_(&rankedThroats)
    {
        alpha_ = getParam<Scalar>("Particles.Alpha", 0.85);
        beta_  = getParam<Scalar>("Particles.Beta", 3.2);
        initializeData_();
        doActivateParticlesAtInlet_ = getParam<bool>("Particles.ActivateParticlesAtInlet", true);
        injectionProbability_ = getParam<Scalar>("Particles.InjectionProbability", 0.50);
        minThroatLength_ = getParam<Scalar>("Grid.MinThroatLength", 0.50);
    }
    // run is more of a "step" where we iterate one dt.
    void run(const double dt)
    {
        // activate new particles at the inlet
        if (doActivateParticlesAtInlet_)
            activateParticlesAtInlet_(dt);

        // move the particles with the given velocity field through the grid
        cloud_->forEachActiveParticle([&](auto& p){
            moveParticle_(p, dt);
        });
    }

    std::shared_ptr<const Cloud> cloud() const { return cloud_; }
    const std::vector<ParticleData>& data() const { return data_; }

private:
    // spawn particles at the inlet during the current dt step
    void activateParticlesAtInlet_(const Scalar dt)
    {
        if (inlets_.empty())
            return;

        // random distribution for spawning a particle.
        std::bernoulli_distribution spawn(injectionProbability_);

        for (const auto& inlet : inlets_)
        {
            if (!spawn(rndGen_))
                continue;

            auto& particle = cloud_->spawnParticle();
            particle.setPosition(inlet.position);

            data_.resize(cloud_->size(false)); // ensure we have a slot for the new id
            auto& pd = data_[particle.id()];
            pd.elementIdx     = inlet.elementIdx;
            pd.remainingTime  = dt; // optional random sub-step activation
            pd.radius         = 20e-6; // fixed default
            pd.s = 0.0;
        }
        doActivateParticlesAtInlet_ = false;
        updateGlobalBubblePosition_(particle, pd);
    }

    void moveParticle_(Particle& particle, const Scalar dt)
    {
        auto& pd = data_[particle.id()];
        pd.remainingTime = dt;

        while (pd.remainingTime > 0.0)
        {
            const auto throatIdx = pd.elementIdx;
            const auto& elem = gridGeometry1D_->element(throatIdx);
            const auto geom = elem.geometry();

            // endpoints, oriented so s increases along buoyancy
            // isn't orientation already managed elsewhere??
            GlobalPosition a = geom.corner(0);
            GlobalPosition b = geom.corner(1);

            auto gmid = gravity_((a + b) * 0.5);
            GlobalPosition buoy = gmid; buoy *= -1.0;
            GlobalPosition tvec = b - a;
            if (buoy * tvec < 0.0)
                std::swap(a, b);

            const Scalar L = (b - a).two_norm();
            if (L < minThroatLength_)
            {
                std::cout << "Found a very short throat...?\n";
            }

            // --- speed on this throat ---
            const Scalar vHR = velocityHadamardRybczynski_(pd.radius);
            const Scalar A_p = M_PI * pd.radius * pd.radius;
            const Scalar A_t = std::max<Scalar>(throatArea_(throatIdx), 1e-30);
            Scalar constriction = 1.0 - std::pow(A_p / A_t, beta_);
            const Scalar speed = std::max<Scalar>(std::abs(alpha_ * constriction * vHR), 1e-30);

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

            // we reach the pore at s=1 during this remainingTime
            const Scalar dsToEnd = 1.0 - pd.s;
            const Scalar tToEnd = dsToEnd / dsdt;
            pd.remainingTime -= tToEnd;
            pd.s = 1.0;

            // figure out which pore we arrived at (using scvfs)
            const auto poreDofIdx = findPoreBodyAtS1_(throatIdx);
            const auto next = pickNextThroat_(poreDofIdx, throatIdx);
            if (!next)
            {
                cloud_->deactivateParticle(particle);
                return;
            }

            // switch throat and start at s=0
            pd.elementIdx = *next;
            pd.s = 0.0;
            updateGlobalBubblePosition_(particle, pd);

            // loop continues with leftover remainingTime
        }
    }

    std::optional<std::size_t>
    pickNextThroat_(std::size_t poreDofIdx,
                    std::size_t fromThroatIdx) const
    {
        if (!rankedThroatsOfPore_) return std::nullopt;
        if (poreDofIdx >= rankedThroatsOfPore_->size()) return std::nullopt;

        const auto& ranked = (*rankedThroatsOfPore_)[poreDofIdx];
        for (auto throatIdx : ranked)
        {
            if (throatIdx == fromThroatIdx) continue;
            // if (isThroatBlocked_(poreDofIdx, throatIdx)) continue; // future logic
            return static_cast<std::size_t>(throatIdx);
        }
        return std::nullopt;
    }


    // Unit vector along element chosen to point “upward” according to buoyancy
    GlobalPosition buoyancyDirectionAlongElement_(std::size_t eIdx) const
    {
        const auto& element = gridGeometry1D_->element(eIdx);
        const auto geom = element.geometry();
        const auto x0 = geom.corner(0);
        const auto x1 = geom.corner(1);

        GlobalPosition t = x1 - x0;
        const Scalar len = t.two_norm();
        if (len <= 0.0)
            return GlobalPosition(0.0);

        t /= len;

        // buoyancy direction is opposite gravity
        const auto gmid = gravity_((x0 + x1) * 0.5);
        GlobalPosition b = gmid;
        b *= -1.0;

        // choose sign so that dot(b, t) is positive
        if (b * t < 0.0)
            t *= -1.0;

        return t;
    }

    // Hadamard–Rybczynski rise velocity (YOU fill in physics + fluid props)
    // Keep signature stable: radius + position in case you want spatially varying properties.
    Scalar velocityHadamardRybczynski_(Scalar radius ) const
    {
        // TODO: implement your HR model here.
        // return 2/9 * (Δρ * g * r^2 / μ) * correction(...)
        // For now, return a constant value
        return 0.01;
    }

void initializeData_()
    {
        // pool of inactive particles
        const auto poolSize = getParam<std::size_t>("Particles.TotalParticles", 1000);
        cloud_->resize(poolSize);
        data_.resize(poolSize);

        // element orientation vectors (v0->v1)
        const auto& gv = gridGeometry1D_->gridView();
        orientation_.resize(gv.size(0));

        for (const auto& element : elements(gv))
        {
            const auto eIdx = gridGeometry1D_->elementMapper().index(element);
            const auto geom = element.geometry();
            orientation_[eIdx] = geom.corner(1) - geom.corner(0);

            const Scalar n = orientation_[eIdx].two_norm();
            if (n > 0.0) orientation_[eIdx] /= n;
        }

        // classify boundary inlets (buoyancy inflow boundaries)
        faceType_.resize(gv.size(1), FaceType1D::none);
        initializeInlets_();
        initializeThroatPores_();

        std::cout << "Particle pool size (inactive initially): " << cloud_->size(false) << std::endl;
        std::cout << "Number of inlets: " << inlets_.size() << std::endl;
    }

    void initializeInlets_()
    {
        inlets_.clear();

        const auto& gv = gridGeometry1D_->gridView();

        // 1) local min z of throat midpoints
        Scalar localMinZ = std::numeric_limits<Scalar>::max();

        for (const auto& element : elements(gv))
        {
            const auto geom = element.geometry();
            const auto mid = (geom.corner(0) + geom.corner(1)) * 0.5;
            localMinZ = std::min(localMinZ, mid[2]);
        }

        // 2) global min z (MPI-safe)
        const Scalar globalMinZ = gv.comm().min(localMinZ);

        // 3) tolerance
        const Scalar tol = getParam<Scalar>("Particles.BottomTol", 1e-9);

        // 4) collect “bottom throats”
        for (const auto& element : elements(gv))
        {
            const auto eIdx = gridGeometry1D_->elementMapper().index(element);
            const auto geom = element.geometry();
            const auto mid = (geom.corner(0) + geom.corner(1)) * 0.5;

            if (std::abs(mid[2] - globalMinZ) <= tol)
                inlets_.push_back(Inlet{eIdx, mid});
        }

        std::cout << "Bottom throat z_min(mid) = " << globalMinZ
                << " tol = " << tol
                << " -> bottom throats = " << inlets_.size() << "\n";
    }

    // currently unused but ight be use for something later
    void initializeThroatPores_() 
    {
        const auto& gv = gridGeometry1D_->gridView();
        throatPores_.assign(gv.size(0), {0,0});

        auto fvGeometry = localView(*gridGeometry1D_);

        for (const auto& element : elements(gv))
        {
            const auto eIdx = gridGeometry1D_->elementMapper().index(element);
            fvGeometry.bind(element);

            const SubControlVolume* scvPtr[2] = {nullptr, nullptr};
            int k = 0;
            for (const auto& scv : scvs(fvGeometry))
                scvPtr[k++] = &scv;

            if (k != 2)
                DUNE_THROW(Dune::Exception, "Expected exactly 2 SCVs in a throat element!");

            throatPores_[eIdx][0] = scvPtr[0]->dofIndex();
            throatPores_[eIdx][1] = scvPtr[1]->dofIndex();
        }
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
        const auto& elem = gridGeometry1D_->element(pd.elementIdx);
        const auto geom = elem.geometry();

        GlobalPosition a = geom.corner(0);
        GlobalPosition b = geom.corner(1);

        // orient so that s increases "upwards" (opposite gravity)
        auto gmid = gravity_((a + b) * 0.5);
        GlobalPosition buoy = gmid; buoy *= -1.0;

        GlobalPosition t = b - a;
        if (buoy * t < 0.0)
            std::swap(a, b);

        GlobalPosition x = a;
        x.axpy(pd.s, (b - a)); // x = a + s*(b-a)

        particle.setPosition(x);
    }

    GlobalPosition projectPointOntoSegment_(const GlobalPosition& p,
                                           const GlobalPosition& a,
                                           const GlobalPosition& b) const
    {
        // keeps particle on throat centerline (very useful)
        const auto v = b - a;
        const auto w = p - a;

        const auto proj1 = v*w;
        if (proj1 <= 0.0) return a;

        const auto proj2 = v.two_norm2();
        if (proj2 <= proj1) return b;

        const auto t = proj1 / proj2;
        auto x = a;
        x.axpy(t, v);
        return x;
    }

    Scalar throatArea_(std::size_t eIdx) const
    {
        const auto& element = gridGeometry1D_->element(eIdx);

        // If your spatial params implement throatCrossSectionalArea, prefer it:
        // BUT it needs elemVolVars. If you don't have vol vars here, use the
        // radius interface only if your implementation ignores elemVolVars.

        // Minimal hack (works if your SpatialParams implementation does NOT actually
        // use elemVolVars for throat geometry):
        struct DummyElemVolVars {} dummy;

        const Scalar r = spatialParams_->throatInscribedRadius(element, dummy);
        return M_PI * r * r;
    }

private:
    std::shared_ptr<const GG1D> gridGeometry1D_;
    std::vector<FaceType1D> faceType_;
    std::vector<GlobalPosition> orientation_;
    std::vector<Inlet> inlets_;
    std::vector<ParticleData> data_;
    std::shared_ptr<Cloud> cloud_;
    GravityFunction gravity_;
    bool doActivateParticlesAtInlet_ = true;
    Scalar injectionProbability_;
    Scalar minThroatLength_;
    Scalar alpha_, beta_;
    std::shared_ptr<const SpatialParams> spatialParams_;
    const ThroatRanking* rankedThroatsOfPore_ = nullptr;
    mutable std::mt19937 rndGen_;
    std::vector<std::array<std::size_t,2>> throatPores_; // size = numElements

};

} // end namespace Dumux

#endif