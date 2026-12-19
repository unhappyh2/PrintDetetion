#include <iostream>
#include "segformer/geometry.h"

int main() {
    int w, h, side, inset, x1, y1, x2, y2;
    while (std::cin >> w >> h >> side >> inset >> x1 >> y1 >> x2 >> y2) {
        double r = std::min(double(side)/w, double(side)/h);
        int nw = int(std::nearbyint(w*r)), nh = int(std::nearbyint(h*r));
        int px = (side-nw)/2, py = (side-nh)/2;
        auto rect = roi::restore_segment({x1-px, y1-py, x2-x1, y2-y1}, nw, nh, w, h, inset);
        if (!rect) return 1;
        std::cout << rect->x << ' ' << rect->y << ' ' << rect->x+rect->width
                  << ' ' << rect->y+rect->height << '\n';
    }
}
