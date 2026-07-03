#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;

#include <MeshFEM/FieldSampler.hh>

#include "BindingInstantiations.hh"

namespace {

Eigen::MatrixXd matrixXdFromArray(py::array_t<double, py::array::c_style | py::array::forcecast> arr) {
    auto buf = arr.request();
    if (buf.ndim != 2) throw std::runtime_error("Expected a 2D float array");

    const auto rows = static_cast<Eigen::Index>(buf.shape[0]);
    const auto cols = static_cast<Eigen::Index>(buf.shape[1]);
    Eigen::MatrixXd result(rows, cols);

    const double *data = static_cast<const double *>(buf.ptr);
    for (Eigen::Index i = 0; i < rows; ++i) {
        for (Eigen::Index j = 0; j < cols; ++j)
            result(i, j) = data[i * cols + j];
    }

    return result;
}

Eigen::MatrixXi matrixXiFromArray(py::array_t<int, py::array::c_style | py::array::forcecast> arr) {
    auto buf = arr.request();
    if (buf.ndim != 2) throw std::runtime_error("Expected a 2D integer array");

    const auto rows = static_cast<Eigen::Index>(buf.shape[0]);
    const auto cols = static_cast<Eigen::Index>(buf.shape[1]);
    Eigen::MatrixXi result(rows, cols);

    const int *data = static_cast<const int *>(buf.ptr);
    for (Eigen::Index i = 0; i < rows; ++i) {
        for (Eigen::Index j = 0; j < cols; ++j)
            result(i, j) = data[i * cols + j];
    }

    return result;
}

}

template<class PyFS>
struct SamplingMeshBinder {
    SamplingMeshBinder(PyFS &pyFS) : m_pyFS(pyFS) { }

    template<class Mesh>
    void bind(py::module &/* m */, py::module &/* detail_module */) {
        m_pyFS.def(py::init([](std::shared_ptr<const Mesh> mesh) {
                        return FieldSampler::construct(mesh);
                    }), py::arg("mesh"))
        ;
    }

private:
    PyFS &m_pyFS;
};

PYBIND11_MODULE(field_sampler, m)
{
    py::class_<FieldSampler, std::unique_ptr<FieldSampler>> pyFS(m, "FieldSampler");
    pyFS.def(py::init([](py::array_t<double, py::array::c_style | py::array::forcecast> V,
                         py::array_t<int, py::array::c_style | py::array::forcecast> F) {
                    return FieldSampler::construct(matrixXdFromArray(V), matrixXiFromArray(F));
                }), py::arg("V"), py::arg("F"))
        .def("closestElementAndPoint", [](const FieldSampler &s, py::array_t<double, py::array::c_style | py::array::forcecast> P) {
                using RType = std::tuple<Eigen::VectorXi,  // I
                                         Eigen::MatrixXd>; // C
                auto Pcopy = matrixXdFromArray(P);
                Eigen::VectorXd sq_dists;
                RType result;
                s.closestElementAndPoint(Pcopy, sq_dists, std::get<0>(result), std::get<1>(result));
                return result;
            }, py::arg("P"))
        .def("closestElementAndBaryCoords", [](const FieldSampler &s, py::array_t<double, py::array::c_style | py::array::forcecast> P) {
                using RType = std::tuple<Eigen::VectorXi,  // I
                                         Eigen::MatrixXd>; // B
                auto Pcopy = matrixXdFromArray(P);
                RType result;
                s.closestElementAndBaryCoords(Pcopy, std::get<0>(result), std::get<1>(result));
                return result;
            }, py::arg("P"))
        .def("closestNodeAndSqDist", [](const FieldSampler &s, py::array_t<double, py::array::c_style | py::array::forcecast> P) {
                using RType = std::tuple<Eigen::VectorXi,  // NI
                                         Eigen::VectorXd>; // sqDist
                auto Pcopy = matrixXdFromArray(P);
                RType result;
                s.closestNodeAndSqDist(Pcopy, std::get<0>(result), std::get<1>(result));
                return result;
            }, py::arg("P"))
        .def("contains", [](const FieldSampler &s,
                          py::array_t<double, py::array::c_style | py::array::forcecast> P, double eps) {
                return s.contains(matrixXdFromArray(P), eps);
            }, py::arg("P"), py::arg("eps") = 1e-10)
        .def("sample", [](const FieldSampler &s,
                          py::array_t<double, py::array::c_style | py::array::forcecast> P,
                          py::array_t<double, py::array::c_style | py::array::forcecast> fieldValues) {
                return s.sample(matrixXdFromArray(P), matrixXdFromArray(fieldValues));
            }, py::arg("P"), py::arg("fieldValues")) // Piecewise linear field
        ;

    generateMeshSpecificBindings(m, m, SamplingMeshBinder<decltype(pyFS)>(pyFS));
}
