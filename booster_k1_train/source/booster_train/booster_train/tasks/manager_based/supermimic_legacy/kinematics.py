"""Pure Torch link-frame FK and exact rigid-chain spatial velocities for K1 URDF."""
import math
import xml.etree.ElementTree as ET
import torch
from torch import nn
from .math_utils import multiply, rotate, unit


class Kinematics(nn.Module):
    def __init__(self, path, joint_names, body_names):
        super().__init__()
        xml = ET.parse(path).getroot()
        names = [n.attrib['name'] for n in xml.findall('link')]
        joints = xml.findall('joint')
        roots = set(names) - {j.find('child').attrib['link'] for j in joints}
        if roots != {'Trunk'}:
            raise ValueError(f'K1 root must be Trunk, got {roots}')
        active = {j.attrib['name'] for j in joints if j.attrib['type'] != 'fixed'}
        if active != set(joint_names):
            raise ValueError('URDF/simulator joint set mismatch')
        self.root = names.index('Trunk')
        self.body_ids = [names.index(n) for n in body_names]
        self.link_names = names
        self.tree = []
        known = {'Trunk'}
        xyz, quat, axes = [], [], []
        def vector(s):
            return [float(v) for v in s.split()]
        while joints:
            ready = [j for j in joints if j.find('parent').attrib['link'] in known]
            if not ready:
                raise ValueError('URDF is not a rooted tree')
            for j in ready:
                joints.remove(j)
                parent, child = j.find('parent').attrib['link'], j.find('child').attrib['link']
                known.add(child)
                origin = j.find('origin')
                xyz.append(vector(origin.attrib.get('xyz', '0 0 0')) if origin is not None else [0.]*3)
                r, p, y = vector(origin.attrib.get('rpy', '0 0 0')) if origin is not None else [0.]*3
                cr, sr, cp, sp, cy, sy = math.cos(r/2), math.sin(r/2), math.cos(p/2), math.sin(p/2), math.cos(y/2), math.sin(y/2)
                quat.append([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])
                axis = j.find('axis')
                axes.append(vector(axis.attrib.get('xyz', '1 0 0')) if axis is not None else [1., 0., 0.])
                kind = j.attrib['type']
                if kind not in ('revolute', 'continuous', 'fixed'):
                    raise ValueError(f'Unsupported joint type {kind}')
                self.tree.append((names.index(parent), names.index(child),
                                  -1 if kind == 'fixed' else joint_names.index(j.attrib['name'])))
        for name, values in [('xyz', xyz), ('origin_quat', quat), ('axes', axes)]:
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32))

    def forward(self, state):
        """State: pos3, quat4, q[J], world linear3, BODY angular3, dq[J]."""
        n = (state.shape[-1]-13)//2
        p, q, v, w = [[None]*len(self.link_names) for _ in range(4)]
        p[self.root], q[self.root] = state[..., :3], unit(state[..., 3:7])
        v[self.root] = state[..., 7+n:10+n]
        w[self.root] = rotate(q[self.root], state[..., 10+n:13+n])
        # `rotate` re-normalizes its quaternion argument.  Every quaternion here
        # is built by `unit()`/`multiply()` of unit inputs, so that normalization
        # is an identity; skipping it removes one full-tensor pass per link.
        for k, (parent, child, index) in enumerate(self.tree):
            offset = _rotate_unit(q[parent], self.xyz[k])
            p[child] = p[parent]+offset
            v[child] = v[parent]+torch.linalg.cross(w[parent], offset)
            joint_frame = multiply(q[parent], self.origin_quat[k].expand_as(q[parent]))
            if index >= 0:
                half = state[..., 7+index:8+index]/2
                motion = torch.cat((half.cos(), half.sin()*self.axes[k]), -1)
                q[child] = unit(multiply(joint_frame, motion))
                w[child] = w[parent]+_rotate_unit(joint_frame, self.axes[k])*state[..., 13+n+index:14+n+index]
            else:
                q[child], w[child] = joint_frame, w[parent]
        return tuple(torch.stack([values[i] for i in self.body_ids], -2) for values in (p, q, v, w))


def _rotate_unit(q, v):
    """`rotate` without the input normalization, for provably-unit quaternions."""
    qv, v = torch.broadcast_tensors(q[..., 1:], v)
    uv = torch.linalg.cross(qv, v)
    return v + 2*(q[..., :1]*uv+torch.linalg.cross(qv, uv))
