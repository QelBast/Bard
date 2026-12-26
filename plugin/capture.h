#pragma once
#include <atomic>
#include <array>
#include <cmath>
#include <fstream>
#include <algorithm>
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"

// Only the audio callback writes notes while armed. Its one lock attempt never waits.
struct MidiCapture {
    struct Note {int start,end,pitch,velocity,channel;};
    std::array<Note,8192> notes{};
    std::array<int,2048> active{};
    std::atomic_flag busy=ATOMIC_FLAG_INIT;
    std::atomic<bool> armed{false},full{false};
    std::atomic<int> count{0};
    double clock=0;
    int tempo=120;
    bool begin(){
        if(busy.test_and_set())return false;
        clock=0;count=0;full=false;active.fill(-1);armed=true;
        busy.clear();return true;
    }
    bool stop(){
        armed=false;
        if(busy.test_and_set())return false;
        for(int i:active)if(i>=0)notes[i].end=std::max(notes[i].start+1,int(std::round(clock)));
        active.fill(-1);
        busy.clear();return true;
    }
    void process(ProcessData& data,double rate,int fallback){
        if(!armed||rate<=0||data.numSamples<=0||busy.test_and_set())return;
        if(!armed){busy.clear();return;}
        auto c=data.processContext;
        double bpm=c&&(c->state&ProcessContext::kTempoValid)&&c->tempo>0&&c->tempo<2000?c->tempo:fallback;
        const double step=480.*bpm/(rate*60.);
        if(clock+step*data.numSamples>4092*1920)full=true;
        auto in=data.inputEvents;
        if(in&&!full)for(int j=0;j<in->getEventCount();++j){
            Event e{};
            if(in->getEvent(j,e)!=kResultOk || e.busIndex!=0)continue;
            bool on=e.type==Event::kNoteOnEvent;
            if(!on&&e.type!=Event::kNoteOffEvent)continue;
            int pitch=on?e.noteOn.pitch:e.noteOff.pitch,ch=on?e.noteOn.channel:e.noteOff.channel;
            if(pitch<0||pitch>127||ch<0||ch>15||ch==9)continue;
            int tick=int(std::round(clock+std::clamp(e.sampleOffset,0,data.numSamples-1)*step));
            int& index=active[128*ch+pitch];
            if(index>=0){notes[index].end=std::max(notes[index].start+1,tick);index=-1;}
            if(on&&e.noteOn.velocity>0&&e.noteOn.velocity<=1){
                int n=count.load();
                if(n>=int(notes.size())){full=true;break;}
                if(!n)tempo=std::clamp(int(std::round(bpm)),20,600);
                index=n;
                notes[n]={tick,tick+1,pitch,std::max(1,int(std::round(e.noteOn.velocity*127))),ch};
                count=n+1;
            }
        }
        if(!full)clock+=step*data.numSamples;
        busy.clear();
    }
    bool write(const std::filesystem::path& file){
        if(!stop()||!count||full)return false;
        std::ofstream out(file);
        out<<tempo<<"\n";
        for(int i=0;i<count;++i){
            auto n=notes[i];
            out<<n.start<<" "<<n.end<<" "<<n.pitch<<" "<<n.velocity<<" "<<n.channel<<"\n";
        }
        out.close();return bool(out);
    }
};
