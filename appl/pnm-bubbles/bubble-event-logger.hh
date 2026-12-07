// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later

/*!
 * \file
 * \brief CSV logger for discrete bubble events.
 */
#pragma once

#include <fstream>
#include <iomanip>
#include <string>
#include <limits>
#include <cstddef>

namespace Dumux::Particles {

class BubbleEventLogger
{
public:
    explicit BubbleEventLogger(const std::string& filename)
    : out_(filename)
    {
        out_ << "time,dt,step,event,bubbleId,"
             << "volume,radius,velocity,remainingTime,"
             << "fromPore,toPore,fromThroat,toThroat\n";

        out_ << std::scientific << std::setprecision(16);
    }

    template<class BubblePoreEvent>
    void writeRow(double time,
                  double dt,
                  std::size_t step,
                  const BubblePoreEvent& ev)
    {
        out_ << time << ","
             << dt << ","
             << step << ","
             << eventName(ev.type) << ","
             << ev.bubbleId << ","
             << ev.volume << ","
             << radiusFromVolume(ev.volume) << ","
             << ev.velocity << ","
             << ev.remainingTime << ",";

        writeIndex(ev.fromPore);
        out_ << ",";
        writeIndex(ev.toPore);
        out_ << ",";
        writeIndex(ev.fromThroat);
        out_ << ",";
        writeIndex(ev.toThroat);
        out_ << "\n";
    }

private:
    template<class EventType>
    std::string eventName(EventType type) const
    {
        switch (type)
        {
            case EventType::ChangedThroat: return "changed_throat";
            case EventType::ChangedPore:   return "changed_pore";
            case EventType::Detached:       return "detached";
            case EventType::Growth:       return "growth";
            case EventType::Created:       return "created";
            case EventType::Merged:       return "merged";
            case EventType::Dissolving:    return "dissolving";
            case EventType::Dissolved:     return "dissolved";
            case EventType::Exited:        return "exited";
            case EventType::Moving:        return "moving";
            case EventType::Stuck:        return "stuck";
        }

        return "unknown";
    }

    void writeIndex(std::size_t idx)
    {
        if (idx == std::numeric_limits<std::size_t>::max())
            out_ << "";
        else
            out_ << idx;
    }

    double radiusFromVolume(double volume) const
    {
        return std::cbrt((3.0*volume)/(4.0*M_PI));
    }

    std::ofstream out_;
};

} // namespace Dumux::Particles
