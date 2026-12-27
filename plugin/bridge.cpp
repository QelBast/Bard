#define NOMINMAX
#include "public.sdk/source/vst/vstsinglecomponenteffect.h"
#include "public.sdk/source/main/pluginfactory.h"
#include "public.sdk/source/common/pluginview.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/base/ibstream.h"
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <shlobj.h>
#include <filesystem>
#include <fstream>
#include <vector>
#include <algorithm>
using namespace Steinberg;
using namespace Steinberg::Vst;
namespace fs=std::filesystem;

#include "transport.h"
#include "pluginterfaces/base/keycodes.h"
namespace {
fs::path home(){
    PWSTR root=nullptr;
    if(FAILED(SHGetKnownFolderPath(FOLDERID_LocalAppData,0,nullptr,&root)))return {};
    auto result=fs::path(root)/L"Bard Studio";
    CoTaskMemFree(root);return result;
}
fs::path studioRoot(){
    wchar_t path[32768]{}; DWORD bytes=sizeof(path);
    if(RegGetValueW(HKEY_CURRENT_USER,L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\BardStudio",L"InstallLocation",RRF_RT_REG_SZ,nullptr,path,&bytes)==ERROR_SUCCESS && path[0]) return fs::path(path);
    return home()/L"App";
}
class Panel final: public CPluginView {
    HWND window{},list{},info{},drag{},genres{};
    std::shared_ptr<MidiTransport> transport;
    HANDLE job=nullptr;
    void help(){
        auto pdf=studioRoot()/L"Manuals"/L"Bard-Bridge-RU.pdf";
        if(!fs::exists(pdf)){
            HMODULE module{};wchar_t path[MAX_PATH]{};
            if(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(&home),&module)&&GetModuleFileNameW(module,path,MAX_PATH))
                pdf=fs::path(path).parent_path().parent_path()/L"Resources"/L"Bard-Bridge-RU.pdf";
        }
        if(!fs::exists(pdf)||(INT_PTR)ShellExecuteW(window,L"open",pdf.c_str(),nullptr,nullptr,SW_SHOW)<=32)
            SetWindowTextW(info,L"Откройте Bard-Bridge-RU.pdf из архива плагина.");
    }
    void displayHarmony(){
        const wchar_t* names[]={L"C",L"C#",L"D",L"D#",L"E",L"F",L"F#",L"G",L"G#",L"A",L"A#",L"B"};
        const wchar_t* suffix[]={L"",L"m",L"dim",L"aug",L"7",L"maj7",L"m7"};
        int k=transport->harmony.key.load(), c=transport->harmony.chord.load();
        std::wstring label=L"Тональность ≈ ";
        label+=k<0?L"…":std::wstring(names[k%12])+(k>=12?L" минор":L" мажор");
        label+=L"     ·     Аккорд  ";
        label+=c<0?L"…":std::wstring(names[c%12])+suffix[c/12];
        SetDlgItemTextW(window,15,label.c_str());
        auto chordName=[&](int v){return std::wstring(names[v%12])+suffix[v/12];};
        auto recent=transport->harmony.recent.load();
        std::wstring line=L"Ход  ";
        for(int i=3;i>=0;i--){
            int n=int((recent>>(8*i))&255);
            if(n)line+=chordName(n-1)+L"  ";
        }
        int predicted=transport->harmony.next.load();
        if(predicted<0)predicted=transport->live.predicted.load();
        line+=L"  ·  Прогноз  ";
        line+=predicted<0?L"…":chordName(predicted);
        int rate=transport->live.subdivision.load();
        if(rate)line+=L"  ·  Бас 1/"+std::to_wstring(rate);
        SetDlgItemTextW(window,17,line.c_str());
    }
    void launch(bool extend,bool recorded=false){
        if(job||transport->capture.armed)return;
        auto base=home();if(base.empty())return;
        auto root=studioRoot();
        auto exe=root/L"runtime"/L"python.exe";
        if(!fs::exists(exe)){SetWindowTextW(info,L"Для генерации установите Bard Studio 5.6.");return;}
        const wchar_t* names[]={L"deep-house",L"techno",L"trance",L"dnb",L"tech-house",L"dubstep",L"brostep",L"brazilian-phonk",L"riddim-dubstep",L"melodic-dubstep"};
        std::wstring cmd=L"\""+exe.wstring()+L"\" -m bard.bridge \""+(base/L"Bridge").wstring()+L"\" --genre ";
        int index=int(SendMessageW(genres,CB_GETCURSEL,0,0)); if(index<0||index>=10)return; cmd+=names[index];
        cmd+=L" --bpm "+std::to_wstring(transport->bpm.load());
        if(recorded){
            GUID id{};
            if(FAILED(CoCreateGuid(&id)))return;
            wchar_t tag[40]{};StringFromGUID2(id,tag,40);
            auto folder=base/L"Bridge"/L"Captures";
            fs::create_directories(folder);
            auto file=folder/(std::wstring(tag)+L".txt");
            if(!transport->capture.write(file)){SetWindowTextW(info,L"Нет записи. Подайте ноты на MIDI In и повторите запись.");return;}
            cmd+=L" --capture \""+file.wstring()+L"\"";
        }else if(extend){
            wchar_t path[32768]{};
            OPENFILENAMEW of{};of.lStructSize=sizeof(of);of.hwndOwner=window;
            of.lpstrFilter=L"MIDI\0*.mid;*.midi\0\0";of.lpstrFile=path;of.nMaxFile=32768;
            of.Flags=OFN_FILEMUSTEXIST|OFN_NOCHANGEDIR;
            if(!GetOpenFileNameW(&of))return;
            cmd+=L" --extend \""+std::wstring(path)+L"\"";
        }
        STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};
        if(!CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,nullptr,root.c_str(),&si,&pi)){
            SetWindowTextW(info,L"Ошибка запуска Bard.");return;
        }
        CloseHandle(pi.hThread);job=pi.hProcess;
        SetWindowTextW(info,L"Bard создаёт MIDI на CPU…");
        SetTimer(window,8,300,nullptr);
    }
    void monitor(){
        if(!job||WaitForSingleObject(job,0)!=WAIT_OBJECT_0)return;
        DWORD code=1;GetExitCodeProcess(job,&code);CloseHandle(job);job=nullptr;
        KillTimer(window,8);
        if(!code)refresh();
        else SetWindowTextW(info,L"Ошибка. Для продолжения нужен MIDI 4/4 с одной мелодией и постоянным темпом.");
    }
    std::vector<fs::path> files;
    fs::path folder;
    HBRUSH bg=CreateSolidBrush(RGB(16,20,23));
    HFONT font=CreateFontW(-16,0,0,0,FW_NORMAL,0,0,0,DEFAULT_CHARSET,0,0,CLEARTYPE_QUALITY,0,L"Segoe UI");
    HWND control(LPCWSTR type,LPCWSTR text,int x,int y,int width,int height,int id,DWORD style=0){
        auto h=CreateWindowExW(0,type,text,WS_CHILD|WS_VISIBLE|style,x,y,width,height,window,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),nullptr,nullptr);
        SendMessageW(h,WM_SETFONT,(WPARAM)font,TRUE);return h;
    }
    void refresh(){
        SendMessageW(list,LB_RESETCONTENT,0,0);
        files.clear();folder.clear();
        const auto base=home();
        if(base.empty())return;
        std::string id;
        std::ifstream(base/L"Bridge"/L"current.txt")>>id;
        if(id.size()==32 && id.find_first_not_of("0123456789abcdef")==std::string::npos){
            folder=base/L"Bridge"/id;
            std::error_code ec;
            for(fs::directory_iterator it(folder,ec),end;!ec && it!=end;it.increment(ec)){
                if(it->path().extension()==L".mid" && it->is_regular_file(ec))
                    files.push_back(it->path());
            }
        }
        std::sort(files.begin(),files.end());
        for(auto& file:files)
            SendMessageW(list,LB_ADDSTRING,0,(LPARAM)file.stem().c_str());
        if(!files.empty())SendMessageW(list,LB_SETCURSEL,0,0);
        EnableWindow(drag,!files.empty());
        SetWindowTextW(info,files.empty()?L"В Studio выберите «Экспорт → Bard Bridge», затем обновите список.":L"Выберите партию и перетащите нижнюю кнопку в проект.");
    }
    void transfer(){
        int index=(int)SendMessageW(list,LB_GETCURSEL,0,0);
        if(index<0||size_t(index)>=files.size())return;
        IShellItem* item=nullptr;
        IDataObject* data=nullptr;
        if(SUCCEEDED(SHCreateItemFromParsingName(files[index].c_str(),nullptr,IID_PPV_ARGS(&item)))){
            auto result=item->BindToHandler(nullptr,BHID_DataObject,IID_PPV_ARGS(&data));
            item->Release();
            if(SUCCEEDED(result)){
                DWORD effect=0;
                SHDoDragDrop(window,data,nullptr,DROPEFFECT_COPY,&effect);
                data->Release();return;
            }
        }
        SetWindowTextW(info,L"Не удалось передать MIDI. Откройте папку и импортируйте файл.");
    }
    static LRESULT CALLBACK events(HWND h,UINT msg,WPARAM w,LPARAM l,UINT_PTR,DWORD_PTR ptr){
        auto& self=*reinterpret_cast<Panel*>(ptr);
        try{
            if(msg==WM_NCDESTROY){RemoveWindowSubclass(h,events,1);if(h==self.window)self.window=nullptr;}
            if(msg==WM_LBUTTONDOWN && h==self.drag){
                POINT p{};GetCursorPos(&p);
                if(DragDetect(h,p))self.transfer();
                return 0;
            }
            if(msg==WM_CTLCOLORSTATIC){
                SetTextColor((HDC)w,RGB(124,231,208));SetBkMode((HDC)w,TRANSPARENT);return (LRESULT)self.bg;
            }
            if(msg==WM_ERASEBKGND && h==self.window){
                RECT r;GetClientRect(h,&r);FillRect((HDC)w,&r,self.bg);return 1;
            }
            if(msg==WM_HELP || (msg==WM_COMMAND&&LOWORD(w)==16)){self.help();return TRUE;}
            if(msg==WM_TIMER && w==15){self.displayHarmony();return 0;}
            if(msg==WM_TIMER && w==11){
                auto& rec=self.transport->capture;
                std::wstring label=L"Запись MIDI In   ·   Нот "+std::to_wstring(rec.count.load())+L"   ·   "+std::to_wstring(self.transport->bpm.load())+L" BPM";
                SetWindowTextW(self.info,rec.full?L"Лимит записи. Запишите более короткую фразу.":label.c_str());
                return 0;
            }
            if(msg==WM_COMMAND && LOWORD(w)==10 && HIWORD(w)==CBN_SELCHANGE){
                self.transport->genre=int(SendMessageW(self.genres,CB_GETCURSEL,0,0));return 0;
            }
            if(msg==WM_COMMAND && HIWORD(w)==CBN_SELCHANGE && (LOWORD(w)==13||LOWORD(w)==14)){
                int id=LOWORD(w), value=int(SendDlgItemMessageW(h,id,CB_GETCURSEL,0,0));
                if(id==13 && value>=0 && value<6)self.transport->live.mode=value;
                if(id==14 && value>=0 && value<25)self.transport->live.scale=value;
                SetWindowTextW(self.info,self.transport->live.mode?L"Запустите транспорт. Бас на канале 2, аккорды на канале 3. Воспроизведение файла приостановлено.":L"Сопровождение выключено. MIDI Out воспроизводит выбранную партию.");
                return 0;
            }
            if(msg==WM_TIMER && w==8){self.monitor();return 0;}
            if(msg==WM_COMMAND && HIWORD(w)==BN_CLICKED){
                switch(LOWORD(w)){
                    case 11:{
                        if(self.job)return 0;
                        auto& rec=self.transport->capture;
                        if(rec.armed){
                            KillTimer(h,11);rec.stop();
                            SetWindowTextW(GetDlgItem(h,11),L"Записать заново");
                            SetWindowTextW(self.info,rec.full?L"Запись переполнена. Повторите.":rec.count?L"Фраза записана. Нажмите «Продолжить запись» для создания партий.":L"Не получены ноты. Проверьте MIDI In.");
                        }else if(rec.begin()){
                            SetWindowTextW(GetDlgItem(h,11),L"Стоп записи");SetTimer(h,11,180,nullptr);
                        }
                        return 0;
                    }
                    case 12:if(!self.transport->capture.armed)self.launch(false,true);return 0;
                    case 6:self.launch(false);return 0;
                    case 7:self.launch(true);return 0;
                    case 8:{
                        int i=(int)SendMessageW(self.list,LB_GETCURSEL,0,0);
                        bool ok=i>=0 && size_t(i)<self.files.size() && self.transport->load(self.files[i]);
                        if(ok){self.transport->live.mode=0;SendDlgItemMessageW(h,13,CB_SETCURSEL,0,0);}
                        SetWindowTextW(self.info,ok?L"MIDI Out · старт с первой доли проекта DAW. Запустите транспорт.":L"Нет данных для MIDI Out. Повторите экспорт из Studio 5.6.");
                        return 0;
                    }
                    case 9:self.transport->live.mode=0;SendDlgItemMessageW(h,13,CB_SETCURSEL,0,0);self.transport->queue(std::make_unique<MidiTransport::Clip>());SetWindowTextW(self.info,L"MIDI Out выключен.");return 0;
                    case 1:self.refresh();return 0;
                    case 2:if(!self.folder.empty())ShellExecuteW(h,L"open",self.folder.c_str(),nullptr,nullptr,SW_SHOW);return 0;
                    case 3:{
                        auto root=home();
                        if(root.empty())return 0;
                        auto app=studioRoot()/L"BardStudio.exe";
                        if(!fs::exists(app) || (INT_PTR)ShellExecuteW(h,L"open",app.c_str(),nullptr,app.parent_path().c_str(),SW_SHOW)<=32)
                            SetWindowTextW(self.info,L"Откройте Bard Studio 5.6 вручную и отправьте MIDI через экспорт.");
                        return 0;
                    }
                }
            }
        }catch(...){return 0;}
        return DefSubclassProc(h,msg,w,l);
    }
public:
    explicit Panel(std::shared_ptr<MidiTransport> t):transport(std::move(t)){setRect(ViewRect(0,0,572,699));}
    tresult PLUGIN_API onKeyDown(char16,int16 key,int16) override{
        if(key!=KEY_F1||!window)return kResultFalse;
        help();return kResultTrue;
    }
    ~Panel() override{if(job)CloseHandle(job);if(window)DestroyWindow(window);DeleteObject(bg);DeleteObject(font);}
    tresult PLUGIN_API isPlatformTypeSupported(FIDString type) override{
        return type && !strcmp(type,kPlatformTypeHWND)?kResultTrue:kResultFalse;
    }
    tresult PLUGIN_API attached(void* parent,FIDString type) override{
        if(window||!parent||isPlatformTypeSupported(type)!=kResultTrue)return kResultFalse;
        window=CreateWindowExW(0,L"STATIC",L"",WS_CHILD|WS_VISIBLE|WS_CLIPCHILDREN,0,0,572,699,(HWND)parent,nullptr,nullptr,nullptr);
        if(!window||!SetWindowSubclass(window,events,1,(DWORD_PTR)this))return kResultFalse;
        control(L"STATIC",L"BARD   /   MIDI BRIDGE",18,18,200,26,0);
        control(L"BUTTON",L"Открыть Studio",245,10,154,34,3);
        control(L"BUTTON",L"Обновить",408,10,144,34,1);
        info=control(L"STATIC",L"",18,55,538,43,0);
        list=control(L"LISTBOX",L"",18,98,534,210,4,WS_VSCROLL|LBS_NOINTEGRALHEIGHT);
        drag=control(L"BUTTON",L"Перетащить MIDI в проект",18,322,330,40,5);
        SetWindowSubclass(drag,events,1,(DWORD_PTR)this);
        control(L"BUTTON",L"Открыть папку",358,322,194,40,2);
        genres=control(L"COMBOBOX",L"",18,377,140,200,10,CBS_DROPDOWNLIST);
        for(auto label:{L"Deep House",L"Techno",L"Trance",L"Drum & Bass",L"Tech House",L"Dubstep",L"Brostep",L"Brazilian Phonk",L"Riddim Dubstep",L"Melodic Dubstep"})SendMessageW(genres,CB_ADDSTRING,0,(LPARAM)label);
        SendMessageW(genres,CB_SETCURSEL,transport->genre.load(),0);
        control(L"BUTTON",L"Создать 64 такта",168,374,172,36,6);
        control(L"BUTTON",L"Продолжить MIDI +4",350,374,202,36,7);
        control(L"BUTTON",L"В MIDI Out · выбранная партия",18,425,330,42,8);
        control(L"BUTTON",L"Выключить MIDI",358,425,194,42,9);
        control(L"BUTTON",L"Записать MIDI In",18,483,214,44,11);
        control(L"BUTTON",L"Продолжить запись  +4 такта",242,483,310,44,12);
        control(L"STATIC",L"Сопровождение",18,552,145,30,0);
        auto modes=control(L"COMBOBOX",L"",165,548,214,180,13,CBS_DROPDOWNLIST);
        for(auto name:{L"Выключено",L"Бас",L"Аккорды",L"Бас и аккорды",L"Нейропрогноз · CPU",L"Адаптивный ритм"})SendMessageW(modes,CB_ADDSTRING,0,(LPARAM)name);
        SendMessageW(modes,CB_SETCURSEL,transport->live.mode.load(),0);
        auto keys=control(L"COMBOBOX",L"",390,548,162,290,14,CBS_DROPDOWNLIST|WS_VSCROLL);
        for(auto suffix:{L" мажор",L" минор"})for(auto name:{L"C",L"C#",L"D",L"D#",L"E",L"F",L"F#",L"G",L"G#",L"A",L"A#",L"B"}){
            auto label=std::wstring(name)+suffix;
            SendMessageW(keys,CB_ADDSTRING,0,(LPARAM)label.c_str());
        }
        SendMessageW(keys,CB_ADDSTRING,0,(LPARAM)L"Авто");
        control(L"STATIC",L"",18,605,425,30,15);
        control(L"BUTTON",L"F1  Помощь",445,597,107,36,16);
        control(L"STATIC",L"",18,651,535,36,17);
        displayHarmony();SetTimer(window,15,120,nullptr);
        SendMessageW(keys,CB_SETCURSEL,transport->live.scale.load(),0);
        if(job)SetTimer(window,8,300,nullptr);
        refresh();return CPluginView::attached(parent,type);
    }
    tresult PLUGIN_API removed() override{
        transport->capture.stop();if(window)DestroyWindow(window);
        return CPluginView::removed();
    }
};

class Bridge final: public SingleComponentEffect {
    std::shared_ptr<MidiTransport> transport=std::make_shared<MidiTransport>();
public:
    static FUnknown* create(void*){return static_cast<IAudioProcessor*>(new Bridge);}
    tresult PLUGIN_API initialize(FUnknown* context) override{
        auto status=SingleComponentEffect::initialize(context);
        if(status!=kResultOk)return status;
        addEventInput(STR16("Melody In"),16);
        addEventOutput(STR16("Bard MIDI"),16);
        processContextRequirements.needTempo().needProjectTimeMusic().needTransportState();
        addAudioInput(STR16("Input"),SpeakerArr::kStereo);
        addAudioOutput(STR16("Output"),SpeakerArr::kStereo);
        return kResultOk;
    }
    tresult PLUGIN_API getState(IBStream* stream) override{
        if(!stream)return kInvalidArgument;
        auto& clip=transport->saved;
        int32 mode=transport->live.mode.load(),scale=transport->live.scale.load();
        int32 header[]={0x42415244,transport->genre.load()>=5?3:mode||scale?2:1,transport->genre.load()+(mode<<8)+(scale<<16),int32(clip.size())};
        int32 n=0,bytes=int32(clip.size()*sizeof(MidiTransport::Edge));
        if(stream->write(header,sizeof(header),&n)!=kResultOk||n!=sizeof(header))return kResultFalse;
        if(bytes && (stream->write(clip.data(),bytes,&n)!=kResultOk||n!=bytes))return kResultFalse;
        return kResultOk;
    }
    tresult PLUGIN_API setState(IBStream* stream) override{
        int32 header[4]{},n=0;
        if(!stream||stream->read(header,sizeof(header),&n)!=kResultOk||n!=sizeof(header)
            ||header[0]!=0x42415244||(header[1]<1||header[1]>3)||header[2]<0||(header[2]&255)>(header[1]==3?9:4)
            ||(header[1]==1&&header[2]>4)||((header[2]>>8)&255)>5||(header[2]>>16)>24||header[3]<0||header[3]>500000)return kResultFalse;
        auto clip=std::make_unique<MidiTransport::Clip>(header[3]);
        int32 bytes=int32(clip->size()*sizeof(MidiTransport::Edge));
        if(bytes && (stream->read(clip->data(),bytes,&n)!=kResultOk||n!=bytes))return kResultFalse;
        double prev=0;
        std::array<int,2048> balance{};
        for(auto& e:*clip){
            if(!std::isfinite(e.beat)||e.beat<prev||e.key<0||e.key>=2048||e.velocity<0||e.velocity>127)return kResultFalse;
            balance[e.key]+=e.velocity?1:-1;
            if(balance[e.key]<0)return kResultFalse;
            prev=e.beat;
        }
        for(int held:balance)if(held)return kResultFalse;
        transport->live.scale=header[2]>>16;transport->live.mode=(header[2]>>8)&255;transport->genre=header[2]&255;transport->queue(std::move(clip));return kResultOk;
    }
    IPlugView* PLUGIN_API createView(FIDString type) override{
        return type&&!strcmp(type,ViewType::kEditor)?new Panel(transport):nullptr;
    }
    tresult PLUGIN_API setBusArrangements(SpeakerArrangement* in,int32 n,SpeakerArrangement* out,int32 m) override{
        if(n!=1||m!=1||*in!=*out||(*in!=SpeakerArr::kStereo && *in!=SpeakerArr::kMono))return kResultFalse;
        return SingleComponentEffect::setBusArrangements(in,n,out,m);
    }
    tresult PLUGIN_API canProcessSampleSize(int32 size) override{
        return size==kSample32||size==kSample64?kResultTrue:kResultFalse;
    }
    tresult PLUGIN_API process(ProcessData& d) override{
        transport->render(d,processSetup.sampleRate);
        if(!d.numInputs||!d.numOutputs||d.numSamples<=0)return kResultOk;
        auto& in=d.inputs[0];auto& out=d.outputs[0];
        out.silenceFlags=in.silenceFlags;
        for(int i=0;i<std::min(in.numChannels,out.numChannels);++i){
            if(d.symbolicSampleSize==kSample64){
                if(in.channelBuffers64[i]!=out.channelBuffers64[i])
                    std::copy_n(in.channelBuffers64[i],d.numSamples,out.channelBuffers64[i]);
            }else if(in.channelBuffers32[i]!=out.channelBuffers32[i])
                std::copy_n(in.channelBuffers32[i],d.numSamples,out.channelBuffers32[i]);
        }
        return kResultOk;
    }
};
}
BEGIN_FACTORY_DEF("Bard Studio","","")
DEF_CLASS2(INLINE_UID(0x1CA23BD4,0x78324D51,0x949BB750,0x155D930E),PClassInfo::kManyInstances,
    kVstAudioEffectClass,"Bard Bridge",0,"Fx|Tools","5.6.0",kVstVersionString,Bridge::create)
END_FACTORY
