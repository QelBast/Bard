#pragma once
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include <atomic>
#include <array>
#include <cmath>
#include <memory>
#include <limits>

#include "capture.h"
#include "live.h"
#include "harmony.h"
struct MidiTransport {
    MidiCapture capture;
    LiveBacking live;
    HarmonyInput harmony;
    std::atomic<int> genre{2};
    struct Edge {double beat; int key,velocity;};
    using Clip=std::vector<Edge>;
    Clip saved;
    std::atomic<Clip*> pending{nullptr},retired{nullptr};
    std::atomic<int> bpm{120};
    Clip* current=nullptr;
    double expected=-1;
    std::array<int,2048> held{};
    ~MidiTransport(){delete pending.load();delete retired.load();delete current;}

    // The editor allocates and reclaims clips. Only pointer swaps run in process().
    void queue(std::unique_ptr<Clip> next){
        saved=*next;
        delete retired.exchange(nullptr);
        delete pending.exchange(next.release());
    }
    bool load(fs::path path){
        std::ifstream stream(path.replace_extension(".seq"),std::ios::binary);
        int version=0,ppq=0;
        if(!stream.read((char*)&version,4).read((char*)&ppq,4)||version!=1||ppq<=0||ppq>32767)return false;
        auto notes=std::make_unique<Clip>();
        int begin,end;
        unsigned char bytes[3];
        while(stream.peek()!=EOF){
            if(!stream.read((char*)&begin,4).read((char*)&end,4).read((char*)bytes,3)
                ||begin<0||end<=begin||bytes[0]>=128||!bytes[1]||bytes[1]>127||bytes[2]>=16||notes->size()>=500000)return false;
            int key=bytes[2]*128+bytes[0];
            notes->push_back({double(begin)/ppq,key,bytes[1]});
            notes->push_back({double(end)/ppq,key,0});
        }
        std::sort(notes->begin(),notes->end(),[](auto a,auto b){return a.beat==b.beat?a.velocity<b.velocity:a.beat<b.beat;});
        queue(std::move(notes));return true;
    }
    void render(ProcessData& data,double rate){
        auto c=data.processContext;
        bool valid=c&&(c->state&ProcessContext::kTempoValid)&&c->tempo>0&&c->tempo<2000;
        if(valid)bpm.store(int(std::round(c->tempo)));
        capture.process(data,rate,bpm.load());
        int suggestion=harmony.next.load();
        harmony.read(data,rate);
        auto out=data.outputEvents;
        if(!out){expected=-1;return;}
        if(data.numSamples<1)return;
        bool run=valid&&rate>0&&(c->state&ProcessContext::kPlaying)&&(c->state&ProcessContext::kProjectTimeMusicValid)&&std::isfinite(c->projectTimeMusic);
        double start=run?c->projectTimeMusic:0;
        double step=run?c->tempo/(60*rate):0;
        bool reset=!run||std::abs(start-expected)>step*2;
        if(!retired.load()){
            if(auto next=pending.exchange(nullptr)){
                retired.store(current); current=next;reset=true;
            }
        }
        auto send=[&](int key,int velocity,int offset){
            Event e{};e.sampleOffset=offset;e.ppqPosition=start+offset*step;
            if(velocity){
                e.type=Event::kNoteOnEvent;e.noteOn.channel=key/128;e.noteOn.pitch=key%128;
                e.noteOn.velocity=velocity/127.f;e.noteOn.noteId=key;
            }else{
                e.type=Event::kNoteOffEvent;e.noteOff.channel=key/128;e.noteOff.pitch=key%128;e.noteOff.noteId=key;
            }
            return out->addEvent(e)==kResultOk;
        };
        int mode=live.mode.load(), scale=live.scale.load();
        if(scale==24){
            scale=harmony.key.load();
            if(scale<0 && mode){mode=-1;scale=0;}
        }
        if(live.changed(mode,scale)||reset){
            live.rewind();
            expected=-1;
            for(int key=0;key<2048;++key)if(held[key]){
                if(!send(key,0,0))return;
                held[key]=0;
            }
        }
        if(!run)return;
        expected=start+data.numSamples*step;
        if(mode<0)return;
        if(mode){
            if(!live.play(data,mode,scale,held,send,start,step,reset?-1:suggestion))expected=-1;
            return;
        }
        if(!current)return;
        auto it=std::lower_bound(current->begin(),current->end(),start-step*.5,[](auto e,double b){return e.beat<b;});
        for(;it!=current->end()&&it->beat<expected-step*.5;++it){
            auto& n=held[it->key];
            auto sample=std::clamp(int(std::floor((it->beat-start)/step+.5)),0,data.numSamples-1);
            if(it->velocity){
                if(n||send(it->key,it->velocity,sample))++n;
            }else if(n>1)--n;
            else if(n==1){
                if(!send(it->key,0,sample)){expected=-1;return;}
                n=0;
            }
        }
    }
};
