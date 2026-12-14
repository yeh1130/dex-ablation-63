"""Extra checks specific to the three structured solvers and seven-arm protocol."""
import unittest
from unittest.mock import Mock
import torch
from dex_supermimic.rl.dex_supermimic.ode_world import HandODEWorldModel,pack_velocity
from dex_supermimic.rl.dex_supermimic.state import pack,unpack
from dex_supermimic.rl.dex_supermimic.rotations import so3_exp

class AblationTests(unittest.TestCase):
    def test_state_dependent_field(self):
        # d(qdot) depends on position. Midpoint must re-evaluate the same field using
        # half-step q, and pass the same exogenous context and applied command.
        for solver in ("euler","midpoint","gencoord"):
            with self.subTest(solver=solver):
                h=.2;q=torch.zeros(2,20);qd=q+1;p=torch.ones(2,3);w=p*0
                rot=so3_exp(p*.12);x=pack(q,qd,p,rot,p*.7,w)
                ctx=torch.randn(2,12);u=torch.randn(2,20)
                model=HandODEWorldModel(70,5,(8,),False,kin=None,dt=h,solver=solver,use_fk=False,substeps=4)
                model.delta_norm.var.fill_(1);model.delta_norm.mean.zero_()
                states=[]
                def field(d,control):
                    states.append(d)
                    torch.testing.assert_close(control,u)
                    torch.testing.assert_close(d[:,58:],ctx)
                    f=(d[:,0:1]+2).expand(-1,26)
                    return f, f[:,:5]+3
                model.predict=Mock(side_effect=field)
                out,contact=model(x,u,torch.cat([x,ctx],dim=-1))
                q1,qd1,p1,r1,v1,w1=unpack(out)
                c={"euler":0.,"midpoint":.5,"gencoord":.625}[solver]
                torch.testing.assert_close(q1,q+h*(qd+2*c))
                torch.testing.assert_close(p1,p+h*(p*.7+2*c))
                torch.testing.assert_close(r1,so3_exp(h*(w+2*c))@rot)
                expected_delta=2.1 if solver=="midpoint" else 2.
                torch.testing.assert_close(pack_velocity(out)-pack_velocity(x),torch.full((2,26),expected_delta))
                torch.testing.assert_close(contact,torch.full((2,5),5.))
                self.assertEqual(len(states),2 if solver=="midpoint" else 1)
                if solver=="midpoint":
                    midq,midqd,midp,midr,midv,midw=unpack(states[1][:,:58])
                    torch.testing.assert_close(midq,q+.5*h*qd)
                    torch.testing.assert_close(midqd,qd+1)
    def test_decimation_required(self):
        for bad in (0,None,-1):
            with self.assertRaises(ValueError):
                HandODEWorldModel(58,5,(8,),False,kin=None,dt=.02,solver="gencoord",use_fk=False,substeps=bad)

if __name__=="__main__":unittest.main()
