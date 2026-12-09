// Nœud minimal : un pas de simulation par _PhysicsProcess, sur un RenderingDevice local. Ne relit que les compteurs (16 octets).
using System;
using System.Runtime.InteropServices;
using Godot;

namespace ALife.Sim;

public partial class SimController : Node
{
    [Export] public int Capacity = 140_000;          // large : 2304×1152, 140 000 créatures
    [Export] public int WorldW = 2304, WorldH = 1152;

    RenderingDevice _rd;
    SimBuffers _buf;
    Rid _shader, _pipeline, _set;
    uint _step;
    double _clock;

    public override void _Ready()
    {
        _rd = RenderingServer.CreateLocalRenderingDevice();
        var spirv = GD.Load<RDShaderFile>("res://sim/sim_step.glsl").GetSpirV();
        _shader = _rd.ShaderCreateFromSpirV(spirv);
        _pipeline = _rd.ComputePipelineCreate(_shader);
        _buf = new SimBuffers(_rd, Capacity, WorldW, WorldH);
        _set = _rd.UniformSetCreate(_buf.Uniforms(), _shader, 0);
    }

    public override void _PhysicsProcess(double delta)
    {
        _rd.BufferClear(_buf.Count, 0, 16);
        var list = _rd.ComputeListBegin();
        _rd.ComputeListBindComputePipeline(list, _pipeline);
        _rd.ComputeListBindUniformSet(list, _set, 0);
        Dispatch(list, 0, (uint)(WorldW * WorldH));   // repousse
        _rd.ComputeListAddBarrier(list);
        Dispatch(list, 1, (uint)Capacity);            // créatures
        _rd.ComputeListEnd();
        _rd.Submit();
        _rd.Sync();                                    // shortcut: attente bloquante ; passer à un pas de retard si elle coûte
        _step++;
        _clock += delta;
        if (_clock >= 1.0)
        {
            var c = _buf.ReadCounters();
            GD.Print($"pas {_step} · {Engine.GetFramesPerSecond()} i/s · vivants {c.Alive} · morts/pas {c.Deaths}");
            _clock = 0;
        }
    }

    void Dispatch(long list, uint pass, uint count)
    {
        uint[] pc = { (uint)Capacity, (uint)WorldW, (uint)WorldH, _step, pass, 0, 0, 0 };
        byte[] bytes = MemoryMarshal.AsBytes(pc.AsSpan()).ToArray();
        _rd.ComputeListSetPushConstant(list, bytes, (uint)bytes.Length);
        _rd.ComputeListDispatch(list, (count + 255) / 256, 1, 1);
    }

    public override void _ExitTree()
    {
        _buf?.Dispose();
        if (_shader.IsValid) _rd.FreeRid(_shader);     // libère aussi le pipeline et le jeu d'uniformes qui en dépendent
        _rd?.Free();
    }
}
