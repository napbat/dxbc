RWBuffer<uint> data : register(u0);
cbuffer P : register(b0) { uint n; };
[numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {
    uint v = data[id.x]; uint s = 0;
    [loop] for (uint k = 0; k < n; ++k) { s += v ^ k; }
    data[id.x] = s;
}
