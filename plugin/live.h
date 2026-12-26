#pragma once
#include "backing_weights.h"
// Last attack wins. No heap, locks or external inference on the audio thread.
struct LiveBacking {
    std::atomic<int> mode{0}, scale{0}; // bit 0 bass, bit 1 harmony; 0..11 major, 12..23 minor
    int previousMode=0, previousScale=0, source=-1, noteId=-1;
    int prior=0, phase=0;
    double previousBeat=-1, pulse=1, due=0;
    int bass=-1, accent=0;
    std::atomic<int> predicted{-1};
    std::atomic<int> subdivision{0};
    std::array<float,7> forecast{};
    void rewind(){
        source=-1; prior=phase=0;forecast.fill(0);
        previousBeat=-1;pulse=1;bass=-1;predicted=-1;subdivision=0;
    }
    void predict(int root,int melody){
        using namespace NextChord;
        phase=(phase+1)%4;
        std::copy_n(offset,7,forecast.begin());
        for(int h=0;h<24;h++){
            const float* row=input+25*h;
            float v=std::max(0.f,bias[h]+row[prior]+row[7+root]+row[14+melody]+row[21+phase]);
            for(int k=0;k<7;k++)forecast[k]+=v*output[24*k+h];
        }
        prior=root;
    }
    bool changed(int m,int s){
        bool reset=m!=previousMode || s!=previousScale;
        previousMode=m; previousScale=s;
        return reset;
    }
    template<class Send>
    bool play(ProcessData& data,int m,int s,std::array<int,2048>& held,Send& send,double beat,double step,int suggestion){
        bool adaptive=m==5;
        bool predictive=m>=4;
        if(predictive)m=3;
        auto input=data.inputEvents;
        // Rearticulate only a sustained bass note, never after its source ends.
        auto pulses=[&](int limit){
            if(!adaptive||bass<0||!held[bass]||!(step>0))return true;
            for(int i=0;i<64&&due<beat+(limit-.5)*step;++i){
                int at=std::clamp(int(std::round((due-beat)/step)),0,limit-1);
                if(!send(bass,0,at))return false;
                held[bass]=0;
                if(!send(bass,accent,at))return false;
                held[bass]=1;due+=pulse;
            }
            return true;
        };
        auto release=[&](int offset){
            for(int k=128+36;k<128+48;k++)if(held[k]){
                if(!send(k,0,offset))return false;
                held[k]=0;
            }
            for(int k=256+48;k<256+72;k++)if(held[k]){
                if(!send(k,0,offset))return false;
                held[k]=0;
            }
            source=-1;bass=-1;
            return true;
        };
        constexpr int degrees[2][7]={{0,2,4,5,7,9,11},{0,2,3,5,7,8,10}};
        const auto& scaleNotes=degrees[s/12];
        const int tonic=s%12;
        for(int i=0;input&&i<input->getEventCount();++i){
            Event e{};
            if(input->getEvent(i,e)!=kResultOk||e.busIndex!=0)continue;
            bool attack=e.type==Event::kNoteOnEvent;
            if(!attack&&e.type!=Event::kNoteOffEvent)continue;
            int pitch=attack?e.noteOn.pitch:e.noteOff.pitch;
            int ch=attack?e.noteOn.channel:e.noteOff.channel;
            int id=attack?e.noteOn.noteId:e.noteOff.noteId;
            if(ch<0||ch>=16||ch==9||pitch<0||pitch>127)continue;
            int key=128*ch+pitch, offset=std::clamp(e.sampleOffset,0,data.numSamples-1);
            if(offset>0&&!pulses(offset))return false;
            if(!attack||e.noteOn.velocity==0){
                if(key==source&&(id<0||noteId<0||id==noteId)&&!release(offset))return false;
                continue;
            }
            if(!(e.noteOn.velocity>0&&e.noteOn.velocity<=1))continue;
            if(offset>0 && adaptive && bass>=0 && due<beat+(offset+.5)*step)due+=pulse;
            if(!release(offset))return false;
            source=key;noteId=id;
            // Prefer tonic, dominant and subdominant containing the melody note.
            int root=-1, melody=-1;
            for(int k=0;k<7;++k)if((tonic+scaleNotes[k])%12==pitch%12)melody=k;
            for(int degree:{0,4,3,5,1,2,6}){
                if(melody!=degree && melody!=(degree+2)%7 && melody!=(degree+4)%7)continue;
                if(adaptive&&suggestion>=0&&(tonic+scaleNotes[degree])%12==suggestion%12){root=degree;break;}
                if(root<0 || (predictive && forecast[degree]>forecast[root]))root=degree;
            }
            // Leave chromatic passing tones unharmonized.
            if(root<0)continue;
            if(predictive){
                predict(root,melody);
                int best=int(std::max_element(forecast.begin(),forecast.end())-forecast.begin());
                int third=(scaleNotes[(best+2)%7]-scaleNotes[best]+12)%12;
                int fifth=(scaleNotes[(best+4)%7]-scaleNotes[best]+12)%12;
                predicted=(tonic+scaleNotes[best])%12+12*(fifth==6?2:third==3?1:0);
            }
            auto start=[&](int k,int vel){
                if(!send(k,vel,offset))return false;
                held[k]=1;
                return true;
            };
            int pc=(tonic+scaleNotes[root])%12;
            if(adaptive){
                double now=beat+offset*step, delta=now-previousBeat;
                if(previousBeat<0||delta>=.12){
                    if(previousBeat>=0&&delta<=4)pulse=delta<.375?.25:delta<.75?.5:1.;
                    previousBeat=now;
                }
                subdivision=int(4/pulse);
                due=now+pulse;bass=128+36+pc;accent=20+int(56*e.noteOn.velocity);
            }
            if((m&1)&&!start(128+36+pc,25+int(75*e.noteOn.velocity)))return false;
            if(m&2)for(int j:{0,2,4}){
                int interval=(scaleNotes[(root+j)%7]-scaleNotes[root]+12)%12;
                if(!start(256+48+pc+interval,15+int(62*e.noteOn.velocity)))return false;
            }
        }
        return pulses(data.numSamples);
    }
};
