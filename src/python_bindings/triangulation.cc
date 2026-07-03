#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <pybind11/iostream.h>

#include <MeshFEM/FEMMesh.hh>
#include <MeshFEM/Triangulate.h>
#include <MeshFEM/Utilities/MeshConversion.hh>

#include <tuple>

namespace py = pybind11;

PYBIND11_MODULE(triangulation, m) {
    m.doc() = "Triangulation of line segments";

    m.def("triangulate", [](py::sequence pyPts,
                            py::sequence pyEdges,
                            py::object pyHolePts,
                            const double triArea,
                            const bool omitQualityFlag,
                            const std::string &flags,
                            bool outputPointMarkers,
                            bool outputEdgeMarkers) {
            std::vector<Eigen::Vector2d> pts;
            pts.reserve(py::len(pyPts));
            for (py::handle p : pyPts) {
                py::sequence sp = py::reinterpret_borrow<py::sequence>(p);
                if (py::len(sp) != 2) throw std::runtime_error("Expected 2D points");
                pts.emplace_back(sp[0].cast<double>(), sp[1].cast<double>());
            }

            std::vector<std::pair<size_t, size_t>> edges;
            edges.reserve(py::len(pyEdges));
            for (py::handle e : pyEdges) {
                py::sequence se = py::reinterpret_borrow<py::sequence>(e);
                if (py::len(se) != 2) throw std::runtime_error("Expected edge endpoint pairs");
                edges.emplace_back(se[0].cast<size_t>(), se[1].cast<size_t>());
            }

            std::vector<Point2D> holePts;
            if (!pyHolePts.is_none()) {
                py::sequence holes = py::reinterpret_borrow<py::sequence>(pyHolePts);
                holePts.reserve(py::len(holes));
                for (py::handle h : holes) {
                    py::sequence sh = py::reinterpret_borrow<py::sequence>(h);
                    if (py::len(sh) != 2) throw std::runtime_error("Expected 2D hole points");
                    holePts.emplace_back(sh[0].cast<double>(), sh[1].cast<double>());
                }
            }

            std::vector<MeshIO::IOVertex > vertices;
            std::vector<MeshIO::IOElement> elements;
            std::vector<int> pointMarkers;
            std::vector<std::array<int, 2>> edgeMarkers;
            triangulatePSLG(pts, edges, holePts,
                            vertices, elements, triArea, flags,
                            &pointMarkers,
                            &edgeMarkers,
                            omitQualityFlag);
            py::list l;
            l.append(getV(vertices));
            l.append(getF(elements));
            if (outputPointMarkers) {
                Eigen::VectorXi pm = Eigen::Map<Eigen::VectorXi>(pointMarkers.data(), pointMarkers.size());
                l.append(pm);
            }
            if (outputEdgeMarkers) {
                const size_t nem = edgeMarkers.size();
                Eigen::MatrixX2i em(nem, 2);
                for (size_t i = 0; i < nem; ++i) {
                    em(i, 0) = edgeMarkers[i][0];
                    em(i, 1) = edgeMarkers[i][1];
                }
                l.append(em);
            }
            return py::tuple(l);
        }, py::arg("pts"), py::arg("edges"), py::arg("holePts") = py::none(), py::arg("triArea") = 0.01, py::arg("omitQualityFlag") = false, py::arg("flags") = "", py::arg("outputPointMarkers") = true, py::arg("outputEdgeMarkers") = false);

    m.def("refineTriangulation",
            [](Eigen::Ref<const Eigen::MatrixX2d> V,
               Eigen::Ref<const Eigen::MatrixX3i> F,
               const double triArea,
               const std::vector<double> &perTriangleArea,
               const std::string &additionalFlags,
               const std::string &overrideFlags) {
            auto inVertices =  getMeshIOVertices(V);
            auto inTriangles = getMeshIOElements(F);
            std::vector<MeshIO::IOVertex > outVertices;
            std::vector<MeshIO::IOElement> outTriangles;

            refineTriangulation(inVertices, inTriangles,
                                outVertices, outTriangles,
                                triArea, perTriangleArea, additionalFlags, overrideFlags);
            auto outV = getV(outVertices);
            auto outF = getF(outTriangles);
            return std::make_pair(outV, outF);
        }, py::arg("V"), py::arg("F"), py::arg("triArea"), py::arg("perTriangleArea") = std::vector<double>(),
           py::arg("additionalFlags") = "", py::arg("overrideFlags") = "");
}
