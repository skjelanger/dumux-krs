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

    // values stored for each particle
    struct ParticleData
    {
        std::size_t elementIdx; // in which element this particle is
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
        {
            std::cout << "No inlets.\n";
            return;
        }

        // random distribution for spawning a particle.
        std::bernoulli_distribution spawn(injectionProbability_);

        for (const auto& inlet : inlets_)
        {
            if (!spawn(rndGen_)){
                std::cout << "Not spawning! \n";
                continue;
            }

            auto& particle = cloud_->spawnParticle();
            std::cout << "Spawning a particle.\n";
            particle.setPosition(inlet.position);

            data_.resize(cloud_->size(false)); // ensure we have a slot for the new id
            auto& pd = data_[particle.id()];
            pd.elementIdx     = inlet.elementIdx;
            pd.remainingTime  = dt; // optional random sub-step activation
            pd.radius         = 20e-6; // fixed default
        }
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

            // project onto current throat segment
            const auto curPos = projectPointOntoSegment_(particle.position(), geom.corner(0), geom.corner(1));

            // --- speed on this throat ---
            const Scalar vHR = velocityHadamardRybczynski_(pd.radius, curPos);
            const Scalar A_p = M_PI * pd.radius * pd.radius;
            const Scalar A_t = std::max<Scalar>(throatArea_(throatIdx), 1e-30);

            const Scalar constriction = 1.0 - std::pow(A_p / A_t, beta_);
            const Scalar speed = std::max<Scalar>(std::abs(alpha_ * constriction * vHR), 1e-30);

            // direction (buoyancy along element)
            GlobalPosition velocity = buoyancyDirectionAlongElement_(throatIdx);
            velocity *= speed;

            // tentative end position if we stayed on this element for remainingTime
            auto endPos = curPos;
            endPos.axpy(pd.remainingTime, velocity);

            // stays inside element
            if (intersectsPointGeometry(endPos, geom))
            {
                particle.setPosition(endPos);
                pd.remainingTime = 0.0;
                return;
            }

            // Otherwise: we will exit this throat through one of its end scvfs
            auto fvGeometry = localView(*gridGeometry1D_);
            fvGeometry.bind(elem);
            const auto dir = endPos - curPos;

            // pick the exit scvf in travel direction, and the intersection point ip
            bool foundExit = false;
            GlobalPosition ip(0.0);
            std::size_t poreDofIdx = 0;
            bool isBoundary = false;

            for (const auto& scvf : scvfs(fvGeometry))
            {
                // only consider scvf in direction of travel
                if (scvf.unitOuterNormal()*dir <= 0.0)
                    continue;

                ip = scvf.ipGlobal();
                isBoundary = scvf.boundary();

                // IMPORTANT: in PNM 1D, the scvf knows which inside scv (pore) it belongs to
                const auto& insideScv = fvGeometry.scv(scvf.insideScvIdx());
                poreDofIdx = insideScv.dofIndex();

                foundExit = true;
                break;
            }

            if (!foundExit)
            {
                // should not happen, but avoid infinite loop
                particle.setPosition(curPos);
                pd.remainingTime = 0.0;
                return;
            }

            // time spent to reach pore
            const Scalar travelled = (ip - curPos).two_norm();
            pd.remainingTime -= travelled / speed;

            // move particle exactly to the pore junction point
            particle.setPosition(ip);

            if (isBoundary)
            {
                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                return;
            }

            // choose next throat from ranking for THIS pore
            const auto next = pickNextThroat_(poreDofIdx, throatIdx);
            if (!next)
            {
                // nowhere to go => deactivate or park it
                cloud_->deactivateParticle(particle);
                pd.remainingTime = 0.0;
                return;
            }

            // switch to the next throat element and continue loop with remainingTime
            pd.elementIdx = *next;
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
    Scalar velocityHadamardRybczynski_(Scalar radius, const GlobalPosition& /*pos*/) const
    {
        // TODO: implement your HR model here.
        // return 2/9 * (Δρ * g * r^2 / μ) * correction(...)
        // For now, return a constant value
        return 0.01;
    }

void initializeData_()
    {
        // pool of inactive particles
        const auto poolSize = getParam<std::size_t>("Particles.TotalCloudSize", 10000);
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
        initializeFaceTypes_(faceType_);
        initializeInlets_();

        std::cout << "Particle pool size (inactive initially): " << cloud_->size(false) << std::endl;
        std::cout << "Number of inlets: " << inlets_.size() << std::endl;
    }

    void initializeFaceTypes_(std::vector<FaceType1D>& faceType) const
    {
        std::fill(faceType.begin(), faceType.end(), FaceType1D::none);

        const auto& gv = gridGeometry1D_->gridView();

        for (const auto& element : elements(gv))
        {
            const auto eIdx = gridGeometry1D_->elementMapper().index(element);
            const auto geom = element.geometry();

            const auto vIdx0 = gv.indexSet().subIndex(element, 0, 1);
            const auto vIdx1 = gv.indexSet().subIndex(element, 1, 1);

            const auto x0 = geom.corner(0);
            const auto x1 = geom.corner(1);

            // buoyancy vector ~ -g
            auto b0 = gravity_(x0); b0 *= -1.0;
            auto b1 = gravity_(x1); b1 *= -1.0;

            const auto d01 = orientation_[eIdx];         // v0 -> v1
            auto d10 = orientation_[eIdx]; d10 *= -1.0;  // v1 -> v0

            // if buoyancy points out of the vertex along the throat => outflow from that vertex
            const Scalar a0 = b0 * d01;
            const Scalar a1 = b1 * d10;

            if (a0 > 0.0) faceType[vIdx0] = FaceType1D::outflow;
            else if (a0 < 0.0) faceType[vIdx0] = FaceType1D::inflow;

            if (a1 > 0.0) faceType[vIdx1] = FaceType1D::outflow;
            else if (a1 < 0.0) faceType[vIdx1] = FaceType1D::inflow;
        }
    }

    void initializeInlets_()
    {
        inlets_.clear();

        const auto& gv = gridGeometry1D_->gridView();

        for (const auto& element : elements(gv))
        {
            auto fvGeometry = localView(*gridGeometry1D_);
            fvGeometry.bind(element);
            const auto eIdx = gridGeometry1D_->elementMapper().index(element);

            for (const auto& scvf : scvfs(fvGeometry))
            {
                if (!scvf.boundary())
                    continue;

                // decide if this boundary is an "inlet" for buoyancy-driven motion:
                // If buoyancy points into the element through this face, treat it as inlet.
                // We can approximate via dot(buoyDir, outerNormal): if negative => pointing inward.
                const auto ip = scvf.ipGlobal();
                auto b = gravity_(ip); b *= -1.0;
                const Scalar s = b * scvf.unitOuterNormal();

                if (s < 0.0)
                    inlets_.push_back(Inlet{eIdx, ip});
            }
        }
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
    Scalar alpha_, beta_;
    std::shared_ptr<const SpatialParams> spatialParams_;
    const ThroatRanking* rankedThroatsOfPore_ = nullptr;
    mutable std::mt19937 rndGen_;

};

} // end namespace Dumux

#endif