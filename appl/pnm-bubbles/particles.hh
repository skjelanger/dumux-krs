// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 *
 * \brief Particle tracker for the microvessel test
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

template<class GG1D>
class ParticleAlgorithm
{
    using Particle = Dumux::Particles::Particle<3>;
    using Cloud = Dumux::Particles::SimpleParticleCloud<Particle>;
    using GlobalPosition = Particle::GlobalPosition;
    using Scalar = double;

    static constexpr int dimWorld = 3;
    static constexpr int dim = 3;

    struct ParticleData
    {
        std::size_t elementIdx; // in which element this particle is
        double time; // at which time the particle lives
    };

    struct Inlet
    {
        std::size_t elementIdx;
        GlobalPosition position;
        double massFlowRate; // in particles per second
    };

    enum class FaceType1D { outflow, inflow };

    struct Line
    {
        static constexpr int mydimension = 1;
        static constexpr int coorddimension = GlobalPosition::dimension;
        const GlobalPosition& corner(int i) const { return c[i]; }
        std::array<std::reference_wrapper<const GlobalPosition>, 2> c;
    };

public:
    ParticleAlgorithm(std::shared_ptr<const GG1D> gg1D,
                                 const std::vector<GlobalPosition>& velocities1D,
                                 const std::vector<double>& radius)
    : gridGeometry1D_(gg1D)
    , velocities1D_(velocities1D)
    , radius_(radius)
    , cloud_(std::make_shared<Cloud>())
    {
        initializeData_();

        doActivateParticlesAtInlet_ = getParam<bool>("Particles.ActivateParticlesAtInlet", false);
    }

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

    std::shared_ptr<const Cloud> cloud() const
    { return cloud_; }

    const std::vector<ParticleData>& data() const
    { return data_; }

    void updateData(const std::vector<GlobalPosition>& velocities1D)
    {
        velocities1D_ = velocities1D;
        updateFaceTypes_(faceType_, inlets_);
    }

    // what does this function do?? Remove??
    void computeFrequenciesOverDepth(const double zMin,
                                     const double zMax,
                                     std::size_t numCells,
                                     std::vector<int>& freq) const
    {
        freq.assign(numCells, 0);
        for (const auto& p : particles(*cloud_))
        {
            const auto z = p.position()[2];
            std::size_t index = static_cast<std::size_t>(std::floor((z-zMin)/(zMax-zMin)*numCells));
            if (index < numCells)
                ++freq[index];
        }
    }

private:
    void activateParticlesAtInlet_(const double dt)
    {
        std::uniform_real_distribution<double> timeDist(0.0, dt);
        for (const auto& inlet : inlets_)
        {
            const auto averageNumParticles = inlet.massFlowRate*dt*particleDensity_;
            int numParticles = static_cast<int>(std::floor(averageNumParticles));
            const auto p = averageNumParticles - std::floor(averageNumParticles);
            const auto roll = prob(rndGen_);
            if (roll < p)
                ++numParticles;

            for (int i = 0; i < numParticles; ++i)
            {
                auto& particle = cloud_->spawnParticle();
                particle.setPosition(inlet.position);
                data_.resize(cloud_->size(false));
                auto& particleData = data_[particle.id()];
                particleData.domainIdx = 0;
                particleData.elementIdx = inlet.elementIdx;
                particleData.time = timeDist(rndGen_);
            }
        }
    }

    void moveParticle_(Particle& particle, const double dt)
    {
        auto& particleData = data_[particle.id()];
        particleData.time = dt;
        auto particleVelocity = particleData.domainIdx == 0 ?
            velocities1D_[particleData.elementIdx].two_norm();

        // (1) time loop until time integration is finished
        while (particleData.time > 0.0 && particleVelocity > 0.0)
        {
            const auto tStartIteration = particleData.time;
            moveParticleInVessel_(particle);
            if (particleData.time >= tStartIteration)
            {
                //std::cerr << "Particle did not move in vessel!" << std::endl;
                return;
                //DUNE_THROW(Dune::InvalidStateException, "Particle did not move in vessel!");
            }
            particleVelocity = velocities1D_[particleData.elementIdx].two_norm();
        }
    }

    void moveParticleInVessel_(Particle& particle)
    {
        auto& particleData = data_[particle.id()];
        assert(particleData.domainIdx == 0);
        assert(particleData.time > 0.0);

        const auto eIdx = particleData.elementIdx;
        const auto& element = gridGeometry1D_->element(eIdx);
        const auto geometry = element.geometry();

        auto velocity = velocities1D_[eIdx];
        velocity *= velPerturbation_(rndGen_);

        const auto startPos = projectPointOntoSegment_(particle.position(), geometry.corner(0), geometry.corner(1));
        auto endPos = startPos;
        endPos.axpy(particleData.time, velocity);

        // we go to a neighboring element
        const auto fvGeometry = localView(*gridGeometry1D_).bind(element);
        assert(fvGeometry.numScvf() == 2);

        const auto dir = endPos-startPos;
        for (const auto& scvf : scvfs(fvGeometry))
        {
            if (scvf.unitOuterNormal()*dir >= -0.99*dir.two_norm())
            {
                if (scvf.boundary())
                {
                    cloud_->deactivateParticle(particle);
                    particleData.time = 0.0;
                    return;
                }

                // we are at a regular face
                else if (scvf.numOutsideScvs() == 1)
                {
                    auto newPos = scvf.ipGlobal();
                    particle.setPosition(newPos);
                    particleData.elementIdx = scvf.outsideScvIdx();
                    particleData.time -= (newPos-startPos).two_norm()/velocity.two_norm();
                    return;
                }

                // we might have several options, count outflows
                else
                {
                    Dune::ReservedVector<std::pair<std::size_t, double>, 6> outflowOptions;
                    double outflowSum = 0.0;
                    for (int i = 0; i < scvf.numOutsideScvs(); ++i)
                    {
                        const auto& flipScvf = fvGeometry.flipScvf(scvf.index(), i);
                        const auto nIdx = flipScvf.insideScvIdx();
                        const auto nFlux = velocities1D_[nIdx]*flipScvf.unitOuterNormal();
                        if (nFlux < 0.0)
                        {
                            const auto r = radius_[nIdx];
                            const auto flowRate = -nFlux*M_PI*r*r;
                            outflowOptions.emplace_back(i, flowRate);
                            outflowSum += flowRate;
                        }
                    }

                    if (outflowOptions.empty())
                        DUNE_THROW(Dune::InvalidStateException, "No outflow vessel found at internal facet!");

                    else if (outflowOptions.size() == 1)
                    {
                        auto newPos = scvf.ipGlobal();
                        particle.setPosition(newPos);
                        particleData.elementIdx = scvf.outsideScvIdx(outflowOptions[0].first);
                        particleData.time -= (newPos-startPos).two_norm()/velocity.two_norm();
                        return;
                    }

                    const auto roll = probability_(rndGen_)*outflowSum;
                    double sum = 0.0;

                    for (const auto& option : outflowOptions)
                    {
                        sum += option.second;
                        if (sum >= roll)
                        {
                            auto newPos = scvf.ipGlobal();
                            particle.setPosition(newPos);
                            particleData.elementIdx = scvf.outsideScvIdx(option.first);
                            particleData.time -= (newPos-startPos).two_norm()/velocity.two_norm();
                            return;
                        }
                    }
                }
            }
        }

        DUNE_THROW(Dune::InvalidStateException, "Particle lost in vessel!");
    }

    void updateFaceTypes_(std::vector<FaceType1D>& faceType, std::vector<Inlet>& inlets) const
    {
        inlets.clear();
        const auto& gridView = gridGeometry1D_->gridView();
        for (const auto& element : elements(gridView))
        {
            const auto eIdx = gridGeometry1D_->elementMapper().index(element);
            const auto& velocity = velocities1D_[eIdx];

            auto fvGeometry = localView(*gridGeometry1D_);
            fvGeometry.bindElement(element);

            for (const auto& scvf : scvfs(fvGeometry))
            {
                const auto flux = velocity*scvf.unitOuterNormal();
                const auto indexInInside = (scvf.unitOuterNormal()*orientation_[eIdx] > 0.0) ? 1 : 0;
                const auto vIdx = gridView.indexSet().subIndex(element, indexInInside, 1);

                if (scvf.boundary())
                {
                    if (flux >= 0.0)
                        faceType[vIdx] = FaceType1D::outflow;
                    else
                    {
                        faceType[vIdx] = FaceType1D::inflow;
                        const auto radius = radius_[eIdx];
                        inlets.emplace_back(Inlet{eIdx, scvf.ipGlobal(), velocity.two_norm()*scvf.area()*M_PI*radius*radius*1030.0});
                    }
                }

                // inner nodes only have one outside neighbor
                else if (scvf.numOutsideScvs() == 1)
                    faceType[vIdx] = FaceType1D::inner;

                // junction nodes have more
                else if (scvf.numOutsideScvs() > 1)
                {
                    int countInflow = 0; int countOutflow = 0;
                    if (flux >= 0.0)
                        countInflow += 1;
                    else
                        countOutflow += 1;

                    for (int i = 0; i < scvf.numOutsideScvs(); ++i)
                    {
                        const auto& flipScvf = fvGeometry.flipScvf(scvf.index(), i);
                        const auto nIdx = flipScvf.insideScvIdx();
                        const auto nFlux = velocities1D_[nIdx]*flipScvf.unitOuterNormal();
                        if (nFlux >= 0.0)
                            countInflow += 1;
                        else
                            countOutflow += 1;
                    }

                    if (countInflow > 1 && countOutflow == 1)
                        faceType[vIdx] = FaceType1D::converging;
                    else if (countInflow > 0 && countOutflow == 2)
                        faceType[vIdx] = FaceType1D::diverging;
                    // else if (countOutflow > 2)
                    //     DUNE_THROW(Dune::NotImplemented, "Node has more than two outflow faces!");
                    // else
                    //     DUNE_THROW(Dune::InvalidStateException, "Wrong faces configuration! "
                    //                 << "outflow: "  << countOutflow << ", inflow: " << countInflow << ".");
                }
            }
        }
    }

    void initializeData_()
    {
        // initially add all particles as inactive particles
        const auto numParticles = getParam<std::size_t>("Particles.TotalCloudSize");
        cloud_->resize(numParticles);
        data_.resize(numParticles);

        const auto& gridView = gridGeometry1D_->gridView();
        orientation_.resize(gridView.size(0));
        for (const auto& element : elements(gridView))
        {
            const auto eIdx = gridGeometry1D_->elementMapper().index(element);
            const auto geometry = element.geometry();
            orientation_[eIdx] = geometry.corner(1)-geometry.corner(0);
            orientation_[eIdx] /= orientation_[eIdx].two_norm();
        }

        // add a dense grid of particles at one height
        // we only need to check whether we are inside the tissue or the vessel
        const auto depth = getParam<double>("Particles.InitialLayerDepth");
        const auto stepSize = 1.0/getParam<double>("Particles.InitialLineDensity", 2e6); // particles per m

        auto lowerLeft = gridGeometry3D_->bBoxMin(); lowerLeft[2] = gridGeometry3D_->bBoxMax()[2]-depth;
        auto upperRight = gridGeometry3D_->bBoxMax(); upperRight[2] = gridGeometry3D_->bBoxMax()[2]-depth;
        while (lowerLeft[0] < upperRight[0])
        {
            while (lowerLeft[1] < upperRight[1])
            {
                auto& particle = cloud_->spawnParticle();
                particle.setPosition(lowerLeft);
                auto& particleData = data_[particle.id()];
                particleData.time = 0.0;

                // check if particle is inside the vessel (domain 0)
                const auto [squaredDistance, eIdx1D] = closestEntity(lowerLeft, gridGeometry1D_->boundingBoxTree(), 100e-6*100e-6);
                const auto radiusSquared = radius_[eIdx1D]*radius_[eIdx1D];
                if (squaredDistance < radiusSquared)
                {
                    particleData.domainIdx = 0;
                    particleData.elementIdx = eIdx1D;
                }

                // find tissue element that contains the particle (domain 1)
                else
                {
                    static constexpr bool isCartesianGrid = Dune::Capabilities::isCartesian<typename GG3D::GridView::Grid>::v;
                    const auto entities = intersectingEntities(lowerLeft, gridGeometry3D_->boundingBoxTree(), isCartesianGrid);
                    if (entities.empty())
                        DUNE_THROW(Dune::InvalidStateException, "No element found for particle in 3D grid!");


                    particleData.domainIdx = 1;
                    particleData.elementIdx = entities[0];
                }
                lowerLeft[1] += stepSize;
            }
            lowerLeft[1] = gridGeometry3D_->bBoxMin()[1];
            lowerLeft[0] += stepSize;
        }

        // print how many active particles we have
        std::cout << "Number of active particles: " << cloud_->size() << std::endl;

        // we assume a stationary velocity field, so we can precompute some stuff
        // find inlets and face types
        faceType_.resize(gridView.size(1), FaceType1D::none);
        updateFaceTypes_(faceType_, inlets_);
    }

    GlobalPosition projectPointOntoSegment_(const GlobalPosition& p, const GlobalPosition& a, const GlobalPosition& b) const
    {
        const auto v = b - a;
        const auto w = p - a;

        const auto proj1 = v*w;
        if (proj1 <= 0.0)
            return a;

        const auto proj2 = v.two_norm2();
        if (proj2 <= proj1)
            return b;

        const auto t = proj1 / proj2;
        auto x = a;
        x.axpy(t, v);
        return x;
    }


    std::shared_ptr<const GG1D> gridGeometry1D_;
    std::shared_ptr<const GG3D> gridGeometry3D_;

    std::vector<GlobalPosition> velocities1D_, velocities3D_;
    std::vector<double> extravasationProbability_, radius_;
    std::vector<FaceType1D> faceType_;
    std::vector<GlobalPosition> orientation_;

    std::vector<std::size_t> outflowElements_;
    std::vector<std::array<std::size_t, 2>> offsetSize_;

    std::vector<Inlet> inlets_;
    std::vector<ParticleData> data_;
    std::shared_ptr<Cloud> cloud_;

    double particleDensity_;
    double velocityPertubationPercent_;
    double posPerturbationMagnitude_;

    std::uniform_real_distribution<double> velPerturbation_;
    std::uniform_real_distribution<double> posPerturbation_;
    std::uniform_real_distribution<double> probability_;

    double diffusionCoefficient3D_;
    double diffusionCoefficient1D_;

    bool doActivateParticlesAtInlet_;
};

} //end namespace Dumux

#endif
