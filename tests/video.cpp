#include "image.h"
#include <cassert>
#include <cmath>
#include <stdexcept>

int main() {
    fastq4::Image still;
    still.width=still.height=64;
    still.gridH=still.gridW=4;
    still.rgb.assign(64*64*3,0);
    fastq4::Images frames(9,still);
    for (size_t i=0;i<frames.size();++i) frames[i].rgb[0]=static_cast<unsigned char>(i);
    auto sampled=fastq4::videoFrames(frames,4,256);
    assert(sampled.frames==4 && sampled.patches()==32);
    assert(sampled.times.size()==2 && sampled.times[0]==.375 && sampled.times[1]==1.625);
    assert(sampled.rgb.size()==4*still.rgb.size());
    int expected[]={0,3,5,8};
    for (int i=0;i<4;++i) assert(sampled.rgb[i*still.rgb.size()]==expected[i]);
    frames.resize(3);
    auto odd=fastq4::videoFrames(frames,2,256);
    assert(odd.times.size()==2 && odd.times[0]==.25 && odd.times[1]==1.);
    assert(odd.rgb.size()==3*still.rgb.size());
    auto single=fastq4::videoFrames({still},2,256);
    assert(single.frames==1 && single.times.size()==1 && single.times[0]==0);
    assert(single.patches()==still.patches());
    auto reduced=fastq4::videoFrames(fastq4::Images(80,still),2,256);
    assert(reduced.patches()==160 && reduced.gridW==2 && reduced.gridH==2);
    auto rejected=[](const fastq4::Images &items, double fps, int budget=256) {
        try { (void)fastq4::videoFrames(items,fps,budget); }
        catch (const std::invalid_argument &) { return true; }
        return false;
    };
    assert(rejected({},2));
    assert(rejected(frames,0));
    assert(rejected(frames,NAN));
    assert(rejected(frames,2,0));
    assert(rejected(fastq4::Images(130,still),2));
    frames[1].width=32;
    assert(rejected(frames,2));
}
