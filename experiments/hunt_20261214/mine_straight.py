"""Lock initial heading. A blocked face gets another mining pass, never a turn."""
from mine_dual import Dual,main

class Straight(Dual):
    turn_every=None
    turn_on_stall=False

    def choose(self,im,s,t):
        initial=self.heading
        name,keys,meta=super().choose(im,s,t)
        assert initial is None or self.heading==initial
        assert self.corner==0
        return name,keys,meta

if __name__=='__main__':main(Straight,'mine_straight01')
