#include "image.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdint>
#include <memory>

// A video is one RGB tensor with a temporal grid. Pair sampled frames before
// spatial merging, and give the last unpaired frame its own timestamp.
namespace fastq4 {
namespace {
Image layout(int width, int height, int count, double fps, int budget,
             std::vector<int> &indices) {
    if (budget < 256 || budget > 65536 || count <= 0 || count > 1000000 ||
        !(fps >= 0.001 && fps <= 1000) || width < 32 || height < 32 ||
        int64_t(width)*height > 16777216 || std::max(width,height) > 200LL*std::min(width,height))
        throw std::invalid_argument("invalid video or missing --image-patches");
    int n = std::min(count, int(std::clamp(count * 2. / fps, 4., 768.)));
    Image result;
    result.frames = n;
    int pairs = (n+1)/2;
    for (int i=0;i<n;++i) {
        indices.push_back(n == 1 ? 0 : int(std::nearbyint(double(i)*(count-1)/(n-1))));
        if ((i%2) || i+1==n)
            result.times.push_back((indices[i&~1]+indices[i])/(2.*fps));
    }
    // Bound the entire temporal grid, not each frame in isolation.
    result.gridW = 2 * int(std::nearbyint(width / 32.));
    result.gridH = 2 * int(std::nearbyint(height / 32.));
    const int limit = std::min(budget, 49152);
    if (result.patches() > limit || result.patches() < 8) {
        const bool shrink = result.patches() > limit;
        double scale = std::sqrt((shrink ? limit : 8) * 256. / (double(width)*height*pairs));
        auto scaled = [&](int side) {
            double steps = side * scale / 32.;
            return 2 * std::max(1,int(shrink ? std::floor(steps) : std::ceil(steps)));
        };
        result.gridW = scaled(width);
        result.gridH = scaled(height);
    }
    if (result.patches() > limit) throw std::invalid_argument("video exceeds patch budget");
    result.width=width;
    result.height=height;
    return result;
}
}

Image videoFrames(const Images &frames, double fps, int budget) {
    if (frames.empty() || frames.size()>768) throw std::invalid_argument("expected 1 to 768 video frames");
    int w=frames[0].width, h=frames[0].height;
    std::vector<int> indices;
    Image result=layout(w,h,int(frames.size()),fps,budget,indices);
    size_t bytes=size_t(w)*h*3;
    if (bytes*frames.size() > maxRgbBytes) throw std::invalid_argument("video frames exceed 48 MiB");
    for (const auto &f:frames)
        if (f.frames || f.width!=w || f.height!=h || f.rgb.size()!=bytes)
            throw std::invalid_argument("video frames have inconsistent shapes");
    result.rgb.reserve(indices.size()*bytes);
    for (int i:indices)
        result.rgb.insert(result.rgb.end(),frames[i].rgb.begin(),frames[i].rgb.end());
    return result;
}
}

#ifdef FASTQ4_VIDEO
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
}
namespace fastq4 {
namespace {
struct Decoder {
    AVFormatContext *file=nullptr;
    AVCodecContext *codec=nullptr;
    AVPacket *packet=nullptr;
    AVFrame *frame=nullptr;
    SwsContext *scale=nullptr;
    int stream=-1;
    ~Decoder() {
        sws_freeContext(scale);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        avformat_close_input(&file);
    }
    explicit Decoder()=default;
    Decoder(const Decoder &)=delete;
    Decoder &operator=(const Decoder &)=delete;
    void open(const std::string &path) {
        AVDictionary *options=nullptr;
        av_dict_set(&options,"protocol_whitelist","file",0);
        av_dict_set(&options,"format_whitelist","mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,gif",0);
        int rc=avformat_open_input(&file,path.c_str(),nullptr,&options);
        av_dict_free(&options);
        if (rc<0 || avformat_find_stream_info(file,nullptr)<0)
            throw std::invalid_argument("cannot read local video");
        const AVCodec *decoder=nullptr;
        stream=av_find_best_stream(file,AVMEDIA_TYPE_VIDEO,-1,-1,&decoder,0);
        if (stream<0 || !decoder) throw std::invalid_argument("missing video stream");
        auto params=file->streams[stream]->codecpar;
        codec=avcodec_alloc_context3(decoder);
        packet=av_packet_alloc();
        frame=av_frame_alloc();
        if (!codec || !packet || !frame) throw std::bad_alloc();
        if (avcodec_parameters_to_context(codec,params)<0) throw std::invalid_argument("video stream parameters");
        codec->thread_count=2;
        codec->max_pixels=16777216;
        if (avcodec_open2(codec,decoder,nullptr)<0) throw std::invalid_argument("unsupported video codec");
    }
    template<class Visit> int read(Visit visit) {
        int count=0;
        for (;;) {
            int status=av_read_frame(file,packet);
            if (status<0 && status!=AVERROR_EOF) throw std::invalid_argument("video read error");
            if (status>=0 && packet->stream_index!=stream) {
                av_packet_unref(packet);
                continue;
            }
            int rc=avcodec_send_packet(codec,status<0?nullptr:packet);
            av_packet_unref(packet);
            if (rc<0) throw std::invalid_argument("invalid video packet");
            for (;;) {
                rc=avcodec_receive_frame(codec,frame);
                if (rc==AVERROR(EAGAIN) || rc==AVERROR_EOF) break;
                if (rc<0 || count>=1000000) throw std::invalid_argument("video decode error or too many frames");
                bool done=visit(count++,*frame);
                av_frame_unref(frame);
                if (done) return count;
            }
            if (status<0) return count;
        }
    }
};
}

Image decodeVideo(const std::string &path,int budget) {
    // Decode on the CLI before loading the model. Never open a URL or pass
    // HTTP input to the demuxer. Streams without a count need a counting pass.
    std::unique_ptr<Decoder> d(new Decoder);
    d->open(path);
    AVStream *stream=d->file->streams[d->stream];
    double fps=av_q2d(av_guess_frame_rate(d->file,stream,nullptr));
    if (!std::isfinite(fps) || fps<=0) fps=24.;
    int64_t count=stream->nb_frames;
    if (count<=0) {
        count=d->read([](int,const AVFrame &){ return false; });
        d.reset(new Decoder);
        d->open(path);
    }
    if (count<=0 || count>1000000) throw std::invalid_argument("invalid video length");
    int w=d->codec->width,h=d->codec->height;
    std::vector<int> indices;
    auto result=layout(w,h,int(count),fps,budget,indices);
    // Convert only the selected frames, straight into the final byte tensor.
    // For large inputs resize here to avoid materializing full resolution RGB.
    if (int64_t(w)*h*result.frames > (16<<20)) {
        result.width=result.gridW*16;
        result.height=result.gridH*16;
    }
    size_t bytes=size_t(result.width)*result.height*3;
    result.rgb.resize(bytes*indices.size()+AV_INPUT_BUFFER_PADDING_SIZE);
    size_t next=0;
    d->read([&](int index,const AVFrame &frame) {
        if (frame.width!=w || frame.height!=h) throw std::invalid_argument("variable video dimensions");
        if (index!=indices[next]) return false;
        d->scale=sws_getCachedContext(d->scale,w,h,AVPixelFormat(frame.format),result.width,result.height,
                                      AV_PIX_FMT_RGB24,SWS_BICUBIC,nullptr,nullptr,nullptr);
        uint8_t *dest[]={result.rgb.data()+bytes*next,nullptr,nullptr,nullptr};
        int stride[]={result.width*3,0,0,0};
        if (!d->scale || sws_scale(d->scale,frame.data,frame.linesize,0,h,dest,stride)!=result.height)
            throw std::invalid_argument("video RGB conversion failed");
        return ++next==indices.size();
    });
    if (next!=indices.size()) throw std::invalid_argument("truncated video");
    result.rgb.resize(bytes*indices.size());
    return result;
}
}
#else
namespace fastq4 {
Image decodeVideo(const std::string &,int) {
    throw std::invalid_argument("video files require FFmpeg development libraries at build time");
}
}
#endif
