#pragma once
// Only process() mutates the rolling window. The UI reads two small snapshots.
struct HarmonyInput {
    std::atomic<int> key{-1}, chord{-1};
    std::array<int,48> history{};
    std::array<int,16> changes{};
    int used=0;
    std::atomic<int> next{-1};
    std::atomic<unsigned> recent{0};
    void remember(int value){
        if(value<0 || (used && changes[used-1]==value))return;
        if(used==16){
            for(int j=1;j<16;++j)changes[j-1]=changes[j];
            --used;
        }
        changes[used++]=value;
        recent.store((recent.load()<<8)|unsigned(value+1));
        next=-1;
        // Back off from the longest repeated suffix to a single known chord.
        for(int n=std::min(4,used-1);n>=1;--n)
            for(int end=used-2;end>=n-1;--end){
                bool equal=true;
                for(int i=0;i<n;i++)if(changes[end-i]!=changes[used-1-i])equal=false;
                if(equal){next=changes[end+1];return;}
            }
    }
    std::array<int,12> histogram{}, sounding{};
    std::array<unsigned char,2048> down{};
    int size=0, cursor=0;
    double expected=-1;
    void reset(){
        size=cursor=0;histogram.fill(0);sounding.fill(0);down.fill(0);
        key=-1;chord=-1;used=0;recent=0;next=-1;
    }
    void estimate(){
        if(size<6 || std::count_if(histogram.begin(),histogram.end(),[](int n){return n>0;})<4)return;
        // Diatonic templates emphasize the tonic, third and fifth.
        constexpr int profile[2][12]={{9,-5,3,-5,6,4,-5,7,-5,3,-5,3},{9,-5,3,6,-5,4,-5,7,3,-5,3,-5}};
        int winner=key.load(),best=-10000;
        for(int s=0;s<24;++s){
            int score=s==key.load()?2:0;
            for(int j=0;j<12;++j)score+=profile[s/12][j]*histogram[(s+j)%12];
            if(score>best){best=score;winner=s;}
        }
        key=winner;
    }
    void identify(){
        constexpr int masks[]={145,137,73,273,1169,2193,1161}; // major, minor, dim, aug, 7, maj7, m7
        int bits=0;
        for(int i=0;i<12;++i)if(sounding[i])bits|=1<<i;
        for(int root=0;root<12;++root){
            int shifted=((bits|(bits<<12))>>root)&4095;
            for(int k=0;k<7;++k)if(shifted==masks[k]){chord=12*k+root;return;}
        }
        chord=-1;
    }
    void read(ProcessData& data,double rate){
        auto c=data.processContext;
        if(c&&(c->state&ProcessContext::kPlaying)&&(c->state&ProcessContext::kProjectTimeMusicValid)
           &&(c->state&ProcessContext::kTempoValid)&&rate>0&&c->tempo>0){
            double step=c->tempo/(60*rate);
            if(expected<0||std::abs(c->projectTimeMusic-expected)>2*step)reset();
            expected=c->projectTimeMusic+step*data.numSamples;
        }else if(expected>=0){reset();expected=-1;}
        auto in=data.inputEvents;
        if(!in)return;
        bool dirty=false;
        for(int i=0;i<in->getEventCount();++i){
            Event e{};
            if(in->getEvent(i,e)!=kResultOk||e.busIndex!=0)continue;
            bool on=e.type==Event::kNoteOnEvent;
            if(!on&&e.type!=Event::kNoteOffEvent)continue;
            int p=on?e.noteOn.pitch:e.noteOff.pitch,ch=on?e.noteOn.channel:e.noteOff.channel;
            if(p<0||p>127||ch<0||ch>15||ch==9)continue;
            int pc=p%12;
            auto& n=down[ch*128+p];
            if(on&&e.noteOn.velocity>0&&e.noteOn.velocity<=1){
                if(n<255){++n;++sounding[pc];}
                if(size==48)--histogram[history[cursor]];
                else ++size;
                history[cursor]=pc;cursor=(cursor+1)%48;++histogram[pc];
                dirty=true;
            }else if(n){--n;--sounding[pc];}
        }
        if(dirty)estimate();
        identify();
        if(dirty)remember(chord.load());
    }
};
