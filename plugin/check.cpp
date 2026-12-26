// Minimal Windows host smoke test for the actual distributable binary.
#include <windows.h>
#include <cstdio>
#include <vector>
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "public.sdk/source/common/memorystream.h"
#include "pluginterfaces/gui/iplugview.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstcomponent.h"
using namespace Steinberg;
using namespace Steinberg::Vst;
struct Events final:IEventList{
    std::vector<Event> items;
    tresult PLUGIN_API queryInterface(const TUID,void**)override{return kNoInterface;}
    uint32 PLUGIN_API addRef()override{return 1;}
    uint32 PLUGIN_API release()override{return 1;}
    int32 PLUGIN_API getEventCount()override{return int(items.size());}
    tresult PLUGIN_API getEvent(int32 i, Event& e)override{e=items.at(i);return kResultOk;}
    tresult PLUGIN_API addEvent(Event& e)override{items.push_back(e);return kResultOk;}
};

static bool capturePanel(HWND child){
    RECT r{};GetClientRect(child,&r);
    int w=r.right,h=r.bottom;
    HDC dc=GetDC(child),mem=CreateCompatibleDC(dc);
    BITMAPINFO info{};auto& bi=info.bmiHeader;
    bi.biSize=sizeof(bi);bi.biWidth=w;bi.biHeight=h;bi.biBitCount=32;bi.biPlanes=1;
    void* pixels=nullptr;
    auto bitmap=CreateDIBSection(dc,&info,DIB_RGB_COLORS,&pixels,nullptr,0);
    if(!bitmap)return false;
    auto old=SelectObject(mem,bitmap);
    SendMessageW(child,WM_PRINT,(WPARAM)mem,PRF_CLIENT|PRF_CHILDREN|PRF_ERASEBKGND);
    GdiFlush();
    BITMAPFILEHEADER file{0x4d42,DWORD(54+4*w*h),0,0,54};
    FILE* f=nullptr;fopen_s(&f,"runs/bridge19.bmp","wb");
    if(!f)return false;
    fwrite(&file,1,sizeof(file),f);fwrite(&bi,1,sizeof(bi),f);
    fwrite(pixels,4,w*h,f);fclose(f);
    SelectObject(mem,old);DeleteObject(bitmap);DeleteDC(mem);ReleaseDC(child,dc);
    return true;
}
int main(){
    OleInitialize(nullptr);
    HMODULE dll=LoadLibraryW(L"runs\\Bridge24\\BardBridge.vst3\\Contents\\x86_64-win\\BardBridge.vst3");
    if(!dll)return 1;
    auto init=(bool(*)())GetProcAddress(dll,"InitDll");
    auto factory=(IPluginFactory*(*)())GetProcAddress(dll,"GetPluginFactory");
    if(!init||!factory||!init())return 2;
    auto f=factory();PClassInfo info{};
    f->getClassInfo(0,&info);
    IComponent* c=nullptr;
    if(f->createInstance(info.cid,IComponent::iid,(void**)&c)!=kResultOk)return 3;
    if(c->initialize(nullptr)!=kResultOk)return 4;
    IEditController* e=nullptr;
    if(c->queryInterface(IEditController::iid,(void**)&e)!=kResultOk)return 5;
    if(c->getBusCount(kEvent,kInput)!=1||c->getBusCount(kEvent,kOutput)!=1)return 9;
    IAudioProcessor* processor=nullptr;
    if(c->queryInterface(IAudioProcessor::iid,(void**)&processor)!=kResultOk)return 10;
    ProcessSetup setup{kRealtime,kSample32,512,48000};
    if(processor->setupProcessing(setup)!=kResultOk)return 11;
    MemoryStream state;
    int32 header[]={0x42415244,1,4,2};
    struct Timed {double beat;int key,vel;};
    Timed notes[]={{0,60,99},{.01,60,0}};
    state.write(header,sizeof(header),nullptr);state.write(notes,sizeof(notes),nullptr);state.seek(0,0,nullptr);
    if(c->setState(&state)!=kResultOk)return 12;
    MemoryStream roundtrip;
    if(c->getState(&roundtrip)!=kResultOk||state.getSize()!=roundtrip.getSize()||memcmp(state.getData(),roundtrip.getData(),state.getSize()))return 13;
    auto host=CreateWindowW(L"STATIC",L"",WS_POPUP,6500,6500,600,670,nullptr,nullptr,nullptr,nullptr);
    for(int i=0;i<3;++i){
        auto view=e->createView(ViewType::kEditor);
        if(!view||view->attached(host,kPlatformTypeHWND)!=kResultOk)return 6;
        HWND child=GetWindow(host,GW_CHILD);
        if(!GetDlgItem(child,4)||!GetDlgItem(child,5)||!GetDlgItem(child,8)||!GetDlgItem(child,10)||!GetDlgItem(child,11)||!GetDlgItem(child,12))return 7;
        SendMessageW(child,WM_COMMAND,1,0);
        if(i==0){
            if(SendMessageW(GetDlgItem(child,10),CB_GETCURSEL,0,0)!=4)return 14;
            SendMessageW(child,WM_COMMAND,11,0);
            ProcessContext ctx{};ctx.tempo=120;ctx.state=ProcessContext::kTempoValid|ProcessContext::kPlaying|ProcessContext::kProjectTimeMusicValid;
            Events in,out;
            Event attack{};attack.type=Event::kNoteOnEvent;attack.noteOn.pitch=72;attack.noteOn.velocity=.7;in.items.push_back(attack);
            ProcessData d;d.numSamples=512;d.inputEvents=&in;d.outputEvents=&out;d.processContext=&ctx;
            if(processor->process(d)!=kResultOk||out.items.size()!=2||out.items[1].sampleOffset!=240)return 15;
            SendMessageW(child,WM_TIMER,11,0);
            wchar_t text[200]{};GetWindowTextW(GetDlgItem(child,-1),text,200);
            SendMessageW(child,WM_COMMAND,11,0);
            HWND info=GetDlgItem(child,0);
            bool found=false;
            for(HWND w=GetWindow(child,GW_CHILD);w;w=GetWindow(w,GW_HWNDNEXT)){
                GetWindowTextW(w,text,200);
                if(wcsstr(text,L"Фраза записана"))found=true;
            }
            if(!found)return 16;
            auto select=[&](int id,int value){
                SendDlgItemMessageW(child,id,CB_SETCURSEL,value,0);
                SendMessageW(child,WM_COMMAND,MAKEWPARAM(id,CBN_SELCHANGE),0);
            };
            select(13,4);select(14,21);
            MemoryStream saved;
            if(c->getState(&saved)!=kResultOk)return 17;
            select(13,0);saved.seek(0,0,nullptr);
            if(c->setState(&saved)!=kResultOk)return 18;
            out.items.clear();in.items[0].sampleOffset=137;
            if(processor->process(d)!=kResultOk||out.items.size()!=4)return 19;
            for(auto& n:out.items)if(n.sampleOffset!=137||n.type!=Event::kNoteOnEvent)return 20;
            if(out.items[0].noteOn.pitch!=45||out.items[0].noteOn.channel!=1||out.items[1].noteOn.channel!=2)return 21;
            ctx.projectTimeMusic+=512./24000;
            Event off{};off.type=Event::kNoteOffEvent;off.noteOff.pitch=72;off.sampleOffset=45;
            in.items[0]=off;out.items.clear();
            if(processor->process(d)!=kResultOk||out.items.size()!=4)return 22;
            for(auto& n:out.items)if(n.sampleOffset!=45||n.type!=Event::kNoteOffEvent)return 23;
            in.items[0]=attack;out.items.clear();ctx.projectTimeMusic+=512./24000;
            if(processor->process(d)!=kResultOk||out.items.size()!=4)return 24;
            ctx.state&=~ProcessContext::kPlaying;out.items.clear();
            if(processor->process(d)!=kResultOk||out.items.size()!=4)return 25;
            for(auto& n:out.items)if(n.sampleOffset!=0||n.type!=Event::kNoteOffEvent)return 26;
            select(13,0);select(14,24);
            ctx.state|=ProcessContext::kPlaying;
            in.items.clear();out.items.clear();
            for(int p:{60,64,67,71,60,64,67}){
                attack.noteOn.pitch=p;in.items.push_back(attack);
            }
            if(processor->process(d)!=kResultOk)return 27;
            SendMessageW(child,WM_TIMER,15,0);
            GetDlgItemTextW(child,15,text,200);
            if(!wcsstr(text,L"C мажор")||!wcsstr(text,L"Cmaj7"))return 28;
            select(13,5);select(14,0);
            std::vector<int> previous={60,64,67,71,60,64,67};
            for(int base:{65,67,60,65}){
                ctx.projectTimeMusic+=512./24000;
                in.items.clear();out.items.clear();
                for(int p:previous){off.noteOff.pitch=p;off.sampleOffset=0;in.items.push_back(off);}
                previous={base,base+4,base+7};
                for(int p:previous){attack.noteOn.pitch=p;attack.sampleOffset=0;in.items.push_back(attack);}
                if(processor->process(d)!=kResultOk)return 30;
            }
            SendMessageW(child,WM_TIMER,15,0);
            GetDlgItemTextW(child,17,text,200);
            if(!wcsstr(text,L"Прогноз  G"))return 31;
            ShowWindow(host,SW_SHOWNOACTIVATE);
            RedrawWindow(child,nullptr,nullptr,RDW_INVALIDATE|RDW_ALLCHILDREN|RDW_UPDATENOW);
            if(!capturePanel(child))return 29;
            puts("C major and Cmaj7 input detected");
            puts("Live A minor, 4 attacks at sample 137, release at 45 and stop passed");
        }
        view->removed();view->release();
        if(GetWindow(host,GW_CHILD))return 8;
    }
    DestroyWindow(host);processor->release();e->release();c->terminate();c->release();f->release();
    ((bool(*)())GetProcAddress(dll,"ExitDll"))();FreeLibrary(dll);
    OleUninitialize();puts("MIDI in/out, state, 3 editor cycles passed");
}
