#include <algorithm>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <vector>
#include "pluginterfaces/vst/ivstaudioprocessor.h"
using namespace Steinberg;
using namespace Steinberg::Vst;
namespace fs=std::filesystem;
#include "transport.h"

struct Events final:IEventList{
    std::vector<Event> items;
    tresult PLUGIN_API queryInterface(const TUID,void**)override{return kNoInterface;}
    uint32 PLUGIN_API addRef()override{return 1;}
    uint32 PLUGIN_API release()override{return 1;}
    int32 PLUGIN_API getEventCount()override{return int(items.size());}
    tresult PLUGIN_API getEvent(int32 i, Event& e)override{e=items.at(i);return kResultOk;}
    tresult PLUGIN_API addEvent(Event& e)override{items.push_back(e);return kResultOk;}
};

int main(int argc,char**argv){
    Events events; ProcessData d;ProcessContext c{};
    d.processContext=&c;d.numSamples=480;d.outputEvents=&events;
    c.tempo=120;c.state=ProcessContext::kPlaying|ProcessContext::kTempoValid|ProcessContext::kProjectTimeMusicValid;
    MidiTransport t;
    Events in;
    d.inputEvents=&in;
    Event attack{};attack.type=Event::kNoteOnEvent;attack.noteOn.pitch=63;attack.noteOn.velocity=.8;attack.sampleOffset=50;
    in.items.push_back(attack);
    d.outputEvents=nullptr;
    t.render(d,48000);assert(t.capture.count==0);
    assert(t.capture.begin());
    for(int i=0;i<16;++i){
        in.items[0].noteOn.pitch=61+(i*3+i/3)%9;
        d.numSamples=12000;
        t.render(d,48000);
        Event off{};off.type=Event::kNoteOffEvent;off.noteOff.pitch=in.items[0].noteOn.pitch;off.sampleOffset=50;
        auto on=in.items[0];in.items[0]=off;
        t.render(d,48000);in.items[0]=on;
    }
    assert(t.capture.stop() && t.capture.count==16);
    assert(t.capture.notes[0].start==1&&t.capture.notes[0].end==241);
    assert(t.capture.write("runs/capture16.txt"));
    d.inputEvents=nullptr;d.outputEvents=&events;d.numSamples=480;
    auto clip=std::make_unique<MidiTransport::Clip>();
    *clip={{0.,60,100},{.01,60,0},{.02,61,90},{.08,61,0}};
    t.queue(std::move(clip));t.render(d,48000);
    assert(events.items.size()==2 && events.items[0].noteOn.pitch==60 && events.items[1].sampleOffset==240);
    c.projectTimeMusic=.02;t.render(d,48000);
    assert(events.items.size()==3 && events.items.back().sampleOffset==0);
    c.state&=~ProcessContext::kPlaying;t.render(d,48000);
    assert(events.items.size()==4 && events.items.back().noteOff.pitch==61);
    c.state|=ProcessContext::kPlaying;c.projectTimeMusic=0;c.tempo=60;t.render(d,48000);
    assert(events.items.size()==5 && t.bpm.load()==60);
    c.projectTimeMusic=3;t.render(d,48000);
    assert(events.items.size()==6 && events.items.back().noteOff.pitch==60);
    assert(argc==2 && t.load(argv[1]));
    events.items.clear(); c.projectTimeMusic=0;d.numSamples=48000*64;
    t.render(d,48000);assert(!events.items.empty());
    MidiTransport live;
    d.numSamples=128;c.tempo=120;c.projectTimeMusic=0;d.inputEvents=&in;
    in.items[0]=attack;in.items[0].noteOn.pitch=64;
    for(int mode:{1,2,3}){
        live.live.mode=mode;
        events.items.clear();
        live.render(d,48000);
        int voices=mode==1?1:mode==2?3:4;
        assert(events.getEventCount()==voices);
        for(auto& e:events.items)assert(e.type==Event::kNoteOnEvent && e.sampleOffset==50);
        d.inputEvents=nullptr;events.items.clear();c.projectTimeMusic+=128./24000;
        live.render(d,48000);assert(!events.getEventCount());
        c.projectTimeMusic=128;live.render(d,48000);
        assert(events.getEventCount()==voices);
        for(auto& e:events.items)assert(e.type==Event::kNoteOffEvent);
        d.inputEvents=&in;
    }
    in.items[0].noteOn.channel=9;events.items.clear();
    live.render(d,48000);assert(events.items.empty());
    in.items[0].noteOn.channel=0;live.render(d,48000);
    live.live.mode=0;events.items.clear();c.projectTimeMusic+=128./24000;
    live.render(d,48000);assert(events.getEventCount()==4);
    live.live.mode=4;
    int differences=0;
    constexpr int pitches[]={60,62,64,65,67,69,71};
    constexpr int fixedBass[]={36,43,36,41,36,41,43};
    for(int i=0;i<84;i++){
        int k=(i*3+i/7)%7;
        in.items[0].noteOn.pitch=pitches[k];
        events.items.clear();c.projectTimeMusic+=128./24000;
        live.render(d,48000);
        auto& bass=events.items[events.items.size()-4];
        assert(bass.type==Event::kNoteOnEvent && bass.sampleOffset==50);
        if(bass.noteOn.pitch!=fixedBass[k])differences++;
        bool match=false;
        for(size_t j=events.items.size()-3;j<events.items.size();j++)
            if(events.items[j].noteOn.pitch%12==pitches[k]%12)match=true;
        assert(match);
    }
    assert(differences>0);
    printf("Forecast changed %d of 84 harmonizations. ",differences);
    live.live.mode=0;events.items.clear();
    live.render(d,48000);assert(live.live.phase==0&&live.live.prior==0);
    printf("Live modes, sustain, seek, channel 10 and disable passed. ");
    MidiTransport autoKey;
    autoKey.live.scale=24;autoKey.live.mode=4;
    events.items.clear();in.items.clear();
    c.projectTimeMusic=0;
    for(int p:{69,72,76}){
        attack.noteOn.pitch=p;in.items.push_back(attack);
    }
    autoKey.render(d,48000);
    assert(autoKey.harmony.key==-1&&autoKey.harmony.chord==21&&events.items.empty());
    c.projectTimeMusic+=128./24000;
    in.items.clear();
    for(int p:{69,72,76,79,69,71}){
        attack.noteOn.pitch=p;in.items.push_back(attack);
    }
    autoKey.render(d,48000);
    assert(autoKey.harmony.key==21&&!events.items.empty());
    in.items.clear();events.items.clear();
    c.projectTimeMusic=99;autoKey.render(d,48000);
    assert(autoKey.harmony.key==-1&&autoKey.harmony.chord==-1);
    for(auto& e:events.items)assert(e.type==Event::kNoteOffEvent);
    printf("Am, auto key, waiting and seek passed. ");
    HarmonyInput loop;
    for(int id:{0,5,7,0,5})loop.remember(id);
    assert(loop.next==7 && (loop.recent.load()&255)==6);
    loop.reset();assert(loop.next==-1&&!loop.recent.load());
    MidiTransport adaptive;adaptive.live.mode=5;
    c.projectTimeMusic=0;c.tempo=120;d.numSamples=12000;in.items.clear();
    attack.noteOn.pitch=60;attack.sampleOffset=0;in.items.push_back(attack);
    events.items.clear();adaptive.render(d,48000);assert(events.items.size()==4);
    c.projectTimeMusic=.5;events.items.clear();
    adaptive.render(d,48000);assert(adaptive.live.subdivision==8);
    c.projectTimeMusic=1;events.items.clear();d.inputEvents=nullptr;
    adaptive.render(d,48000);
    assert(events.items.size()==2&&events.items[0].sampleOffset==0&&events.items[1].noteOn.channel==1);
    c.projectTimeMusic=1.5;events.items.clear();d.inputEvents=&in;
    Event release{};release.type=Event::kNoteOffEvent;release.noteOff.pitch=60;
    in.items[0]=release;
    adaptive.render(d,48000);assert(events.items.size()==4);
    for(auto& e:events.items)assert(e.type==Event::kNoteOffEvent);
    c.projectTimeMusic=2;events.items.clear();in.items.clear();adaptive.render(d,48000);assert(events.items.empty());
    printf("Progression, eighth-note pulse and release passed. ");
    printf("Transport, boundary, stop, seek and tempo passed. Snapshot events: %d\n",events.getEventCount());
}
