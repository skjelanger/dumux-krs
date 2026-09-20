// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later

/*!
 * \file
 * \brief CSV time-series logger for pore-body flow and bubble state.
 */
#pragma once

#include <fstream>
#include <iomanip>
#include <vector>
#include <cstddef>
#include <string>

namespace Dumux::Particles {

class PoreBodyLogger
{
public:
    explicit PoreBodyLogger(const std::string& filename)
    : out_(filename)
    {
        out_ << "time,dt,step,poreDofIdx,z,"
            << "wettingFluxIn,wettingFluxOut,wettingFluxNet,"
            << "nonWettingFluxIn,nonWettingFluxOut,nonWettingFluxNet,"
            << "bubbleVolume,bubbleCount,pW,"
            << "gasMassSource,liquidMassSource,bubbleInjectedGasMass\n";

        out_ << std::scientific << std::setprecision(16);
    }

    void writeRow(double time,
                double dt,
                std::size_t step,
                std::size_t poreDofIdx,
                double z,
                double wettingFluxIn,
                double wettingFluxOut,
                double nonWettingFluxIn,
                double nonWettingFluxOut,
                double bubbleVolume,
                std::size_t bubbleCount,
                double pW,
                double gasMassSource,
                double liquidMassSource,
                double bubbleInjectedGasMass)
    {
        out_ << time << ","
            << dt << ","
            << step << ","
            << poreDofIdx << ","
            << z << ","
            << wettingFluxIn << ","
            << wettingFluxOut << ","
            << wettingFluxIn - wettingFluxOut << ","
            << nonWettingFluxIn << ","
            << nonWettingFluxOut << ","
            << nonWettingFluxIn - nonWettingFluxOut << ","
            << bubbleVolume << ","
            << bubbleCount << ","
            << pW << ","
            << gasMassSource << ","
            << liquidMassSource << ","
            << bubbleInjectedGasMass << "\n";
    }

private:
    std::ofstream out_;
};

} // namespace Dumux::Particles
