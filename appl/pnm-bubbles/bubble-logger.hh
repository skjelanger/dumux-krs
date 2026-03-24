// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 * \brief Efficient histogram + statistics logger for bubble sizes
 */
#ifndef DUMUX_PARTICLES_BUBBLE_HISTOGRAM_LOGGER_HH
#define DUMUX_PARTICLES_BUBBLE_HISTOGRAM_LOGGER_HH

#include <fstream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <stdexcept>

namespace Dumux::Particles {

class BubbleHistogramLogger
{
public:
    BubbleHistogramLogger(const std::string& filename,
                          int numBins,
                          double rMin,
                          double rMax,
                          bool logBins = true,
                          bool writeQuantiles = true)
    : numBins_(numBins)
    , rMin_(rMin)
    , rMax_(rMax)
    , logBins_(logBins)
    , writeQuantiles_(writeQuantiles)
    {
        out_.open(filename, std::ios::out);
        if (!out_)
            throw std::runtime_error("BubbleHistogramLogger: could not open " + filename);

        computeBinEdges_();
        writeHeader_();
        out_ << std::setprecision(16);
    }

    template<class ParticleAlgorithm>
    void write(double time, ParticleAlgorithm& pa)
    {
        std::vector<double> radii;
        radii.reserve(pa.cloud()->size(true));

        pa.cloud()->forEachActiveParticle([&](auto& p){
            radii.push_back(pa.bubbleRadius(pa.data()[p.id()]));
        });

        writeRow_(time, radii);
    }

private:
    void computeBinEdges_()
    {
        edges_.resize(numBins_ + 1);

        if (!logBins_)
        {
            const double dr = (rMax_ - rMin_) / numBins_;
            for (int i = 0; i <= numBins_; ++i)
                edges_[i] = rMin_ + i*dr;
        }
        else
        {
            const double eps = 1e-30;
            const double a = std::max(rMin_, eps);
            const double b = std::max(rMax_, a*(1.0 + 1e-12));
            const double la = std::log(a);
            const double lb = std::log(b);

            for (int i = 0; i <= numBins_; ++i)
                edges_[i] = std::exp(la + (lb - la)*(double(i)/numBins_));
        }
    }

    void writeHeader_()
    {
        out_ << "time,nActive,rMin,rMean,rStd,rMax";
        if (writeQuantiles_)
            out_ << ",p10,p50,p90";

        for (int b = 0; b < numBins_; ++b)
        {
            out_ << ",bin[" << b << "]_"
                 << edges_[b] << "_to_" << edges_[b+1];
        }
        out_ << "\n";
    }

    void writeRow_(double time, std::vector<double>& radii)
    {
        const std::size_t n = radii.size();

        if (n == 0)
        {
            out_ << time << ",0,0,0,0,0";
            if (writeQuantiles_) out_ << ",0,0,0";
            for (int b = 0; b < numBins_; ++b) out_ << ",0";
            out_ << "\n";
            return;
        }

        auto [minIt, maxIt] = std::minmax_element(radii.begin(), radii.end());
        const double rMin = *minIt;
        const double rMax = *maxIt;

        const double mean = std::accumulate(radii.begin(), radii.end(), 0.0) / double(n);

        double var = 0.0;
        for (double r : radii)
        {
            const double d = r - mean;
            var += d*d;
        }
        const double stdev = std::sqrt(var / double(n));

        double p10 = 0.0, p50 = 0.0, p90 = 0.0;
        if (writeQuantiles_)
        {
            std::sort(radii.begin(), radii.end());
            auto q = [&](double f){
                const double idx = f * (double(n) - 1.0);
                const std::size_t i0 = std::size_t(idx);
                const std::size_t i1 = std::min(i0 + 1, n - 1);
                const double t = idx - double(i0);
                return (1.0 - t)*radii[i0] + t*radii[i1];
            };
            p10 = q(0.10);
            p50 = q(0.50);
            p90 = q(0.90);
        }

        std::vector<std::uint64_t> counts(numBins_, 0);
        for (double r : radii)
        {
            if (r < edges_.front()) continue;
            if (r >= edges_.back()) { counts.back()++; continue; }
            const auto it = std::upper_bound(edges_.begin(), edges_.end(), r);
            counts[std::max(0, int(it - edges_.begin()) - 1)]++;
        }

        out_ << time << "," << n
             << "," << rMin << "," << mean << "," << stdev << "," << rMax;

        if (writeQuantiles_)
            out_ << "," << p10 << "," << p50 << "," << p90;

        for (auto c : counts)
            out_ << "," << c;

        out_ << "\n";
    }

private:
    std::ofstream out_;
    int numBins_;
    double rMin_, rMax_;
    bool logBins_, writeQuantiles_;
    std::vector<double> edges_;
};

} // namespace Dumux::Particles

#endif
