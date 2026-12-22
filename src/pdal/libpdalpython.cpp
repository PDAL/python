#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/functional.h>
#include <pybind11/stl/filesystem.h>
#include <iostream>

#include <pdal/pdal_config.hpp>
#include <pdal/StageFactory.hpp>

#define NPY_TARGET_VERSION NPY_1_22_API_VERSION
#define NPY_NO_DEPRECATED_API NPY_1_22_API_VERSION

#define PY_ARRAY_UNIQUE_SYMBOL PDAL_ARRAY_API

#include <numpy/arrayobject.h>

#include "PyArray.hpp"
#include "PyDimension.hpp"
#include "PyPipeline.hpp"
#include "StreamableExecutor.hpp"

namespace py = pybind11;

namespace pdal {
    using namespace py::literals;

    py::object getInfo() {
        return py::module_::import("types").attr("SimpleNamespace")(
                "version"_a = pdal::Config::versionString(),
                "major"_a = pdal::Config::versionMajor(),
                "minor"_a = pdal::Config::versionMinor(),
                "patch"_a = pdal::Config::versionPatch(),
                "debug"_a = pdal::Config::debugInformation(),
                "sha1"_a = pdal::Config::sha1(),
                "plugin"_a = pdal::Config::pluginInstallPath()
        );
    };

   std::vector<py::dict> getDrivers() {
        std::vector<py::dict> drivers;

        pdal::StageFactory f(false);
        pdal::PluginManager<pdal::Stage>::loadAll();
        pdal::StringList stages = pdal::PluginManager<pdal::Stage>::names();

        pdal::StageExtensions& extensions = pdal::PluginManager<pdal::Stage>::extensions();
        for (auto name : stages)
        {
            pdal::Stage *s = f.createStage(name);
            std::string description = pdal::PluginManager<Stage>::description(name);
            std::string link = pdal::PluginManager<Stage>::link(name);
            std::vector<std::string> extension_names = extensions.extensions(name);

            py::dict d(
                "name"_a=name,
                "description"_a=description,
                "streamable"_a=s->pipelineStreamable(),
                "extensions"_a=extension_names
            );
            f.destroyStage(s);
            drivers.push_back(std::move(d));
        }
        return drivers;

    };

   py::object getOptions() {
        py::object json = py::module_::import("json");
        py::dict stageOptions;

        pdal::StageFactory f;
        pdal::PluginManager<pdal::Stage>::loadAll();
        pdal::StringList stages = pdal::PluginManager<pdal::Stage>::names();

        for (auto name : stages)
        {
            pdal::Stage *s = f.createStage(name);
            pdal::ProgramArgs args;
            s->addAllArgs(args);
            std::ostringstream ostr;
            args.dump3(ostr);
            py::str pystring(ostr.str());
            pystring.attr("strip");

            py::object j;

            try {
                j = json.attr("loads")(pystring);
            } catch (py::error_already_set &e) {
                std::cerr << "failed:" << name << "'" << ostr.str() << "'" <<std::endl;
                continue; // skip this one because we can't parse it
            }

            f.destroyStage(s);
            stageOptions[pybind11::cast(name)] = std::move(j);
       }
        return stageOptions;

    };

    std::vector<py::dict> getDimensions() {
        py::object np = py::module_::import("numpy");
        py::object dtype = np.attr("dtype");
        std::vector<py::dict> dims;
        for (const auto& dim: getValidDimensions())
        {
            py::dict d(
                "name"_a=dim.name,
                "description"_a=dim.description,
                "dtype"_a=dtype(dim.type + std::to_string(dim.size))
            );
            dims.push_back(std::move(d));
        }
        return dims;
    };

    std::string getReaderDriver(std::filesystem::path const& p)
    {
        return StageFactory::inferReaderDriver(p.string());
    }

    std::string getWriterDriver(std::filesystem::path const& p)
    {
        return StageFactory::inferWriterDriver(p.string());
    }

    using pdal::python::PipelineExecutor;
    using pdal::python::StreamableExecutor;

    class PipelineIterator : public StreamableExecutor {
    public:
        using StreamableExecutor::StreamableExecutor;

        py::object getSchema() {
            return py::module_::import("json").attr("loads")(
                readString([this]() { return StreamableExecutor::getSchema(); }));
        }

        std::string getLog() {
            return readString([this]() { return StreamableExecutor::getLog(); });
        }

        std::string getSrsWKT2() {
            return readString([this]() { return StreamableExecutor::getSrsWKT2(); });
        }

        std::string getPipeline() {
            return readString([this]() { return StreamableExecutor::getPipeline(); });
        }

        py::array executeNext() {
            PyArrayObject* arr(StreamableExecutor::executeNext());
            if (!arr)
                throw py::stop_iteration();

            return py::reinterpret_steal<py::array>((PyObject*)arr);
        }

        py::object getMetadata() {
            py::object json = py::module_::import("json");

            py::bytes pybytes(readString([this]() {
                std::stringstream strm;
                MetadataNode root = (StreamableExecutor::getMetadata()).clone("metadata");
                pdal::Utils::toJSON(root, strm);
                return strm.str();
            }));
            py::str pystring ( pybytes.attr("decode")("utf-8", "ignore"));

            py::object j;
            j = json.attr("loads")(pystring);

            return j;

        }

    private:
        template <typename F>
        std::string readString(F f) {
            py::gil_scoped_release release;
            return readState(f);
        }

    };

    class Pipeline {
    private:
        std::shared_ptr<PipelineExecutor> getExecutor() {
            if (!_executor)
                _executor = std::make_shared<PipelineExecutor>(getJson(), _inputs, _loglevel, _timing);
            return _executor;
        }

        // Call f with the executor, creating it if necessary. The GIL must be
        // held, and is held when f is called, but f may release it.
        //
        // Whenever the GIL is released another thread can replace the executor
        // or try to use it too, so keep it alive and locked until f is done.
        // Release the GIL while waiting for the lock, as whoever has the lock
        // may need the GIL to finish.
        template <typename F>
        auto withExecutor(F f) {
            std::shared_ptr<PipelineExecutor> executor = getExecutor();
            std::unique_lock<std::recursive_mutex> lock(executor->mutex(), std::defer_lock);
            {
                py::gil_scoped_release release;
                lock.lock();
            }
            return f(*executor);
        }

    public:
        point_count_t execute(pdal::StringList allowedDims) {
            return withExecutor([&](PipelineExecutor& executor) {
                py::gil_scoped_release release;
                return executor.execute(allowedDims);
            });
        }

        point_count_t executeStream(point_count_t streamLimit, pdal::StringList allowedDims) {
            return withExecutor([&](PipelineExecutor& executor) {
                py::gil_scoped_release release;
                return executor.executeStream(streamLimit, allowedDims);
            });
        }

        std::unique_ptr<PipelineIterator> iterator(int chunk_size, int prefetch, pdal::StringList allowedDims) {
            return std::unique_ptr<PipelineIterator>(new PipelineIterator(
                getJson(), _inputs, _loglevel, _timing, chunk_size, prefetch, allowedDims
            ));
        }

        void setInputs(const std::vector<py::object>& inputs) {
            _inputs.clear();
            for (const auto& input_obj: inputs) {
                if (py::isinstance<py::array>(input_obj)) {
                    // Backward compatibility for accepting list of numpy arrays
                    auto ndarray = input_obj.cast<py::array>();
                    _inputs.push_back(std::make_shared<pdal::python::Array>((PyArrayObject*)ndarray.ptr()));
                } else {
                    // Now expected to be a list of pairs: (numpy array, <optional> stream handler)
                    auto input = input_obj.cast<std::pair<py::array, pdal::python::ArrayStreamHandler>>();
                    _inputs.push_back(std::make_shared<pdal::python::Array>(
                            (PyArrayObject*)input.first.ptr(),
                            input.second ?
                                std::make_shared<pdal::python::ArrayStreamHandler>(input.second)
                                : nullptr));
                }
            }
            delExecutor();
        }

        int getLoglevel() { return _loglevel; }

        void setLogLevel(int level) { _loglevel = level; delExecutor(); }

        bool getTiming() { return _timing; }

        void setTiming(bool timing) { _timing = timing; delExecutor(); }

        std::string getLog() { return withExecutor([](PipelineExecutor& e) { return e.getLog(); }); }

        std::string getPipeline() { return withExecutor([](PipelineExecutor& e) { return e.getPipeline(); }); }
        std::string getSrsWKT2() { return withExecutor([](PipelineExecutor& e) { return e.getSrsWKT2(); }); }

        py::object getQuickInfo() {
            py::object json = py::module_::import("json");

            std::string response = withExecutor([](PipelineExecutor& executor) {
                py::gil_scoped_release release;
                return executor.getQuickInfo();
            });
            py::bytes pybytes(response);

            py::str pystring ( pybytes.attr("decode")("utf-8", "ignore"));
            pystring.attr("strip");

            py::object j;
            j = json.attr("loads")(pystring);

            return j;

        }

        py::object getMetadata() {
            py::object json = py::module_::import("json");

            py::bytes pybytes(withExecutor([](PipelineExecutor& e) { return e.getMetadata(); }));
            py::str pystring ( pybytes.attr("decode")("utf-8", "ignore"));

            py::object j;
            j = json.attr("loads")(pystring);

            return j;

        }

        py::object getSchema() {
            return py::module_::import("json").attr("loads")(
                withExecutor([](PipelineExecutor& e) { return e.getSchema(); }));
        }

        std::vector<py::array> getArrays() {
            return withExecutor([](PipelineExecutor& executor) {
                std::vector<py::array> output;
                for (const auto &view: executor.views()) {
                    PyArrayObject* arr(pdal::python::viewToNumpyArray(view));
                    output.push_back(py::reinterpret_steal<py::array>((PyObject*)arr));
                }
                return output;
            });
        }

        std::vector<py::array> getMeshes() {
            return withExecutor([](PipelineExecutor& executor) {
                std::vector<py::array> output;
                for (const auto &view: executor.views()) {
                    PyArrayObject* arr(pdal::python::meshToNumpyArray(view->mesh()));
                    output.push_back(py::reinterpret_steal<py::array>((PyObject*)arr));
                }
                return output;
            });
        }

        std::string getJson() const {
            PYBIND11_OVERRIDE_PURE_NAME(std::string, Pipeline, "toJSON", getJson);
        }

        bool hasInputs() { return !_inputs.empty(); }

        void copyInputs(const Pipeline& other) { _inputs = other._inputs; }

        void delExecutor() { _executor.reset(); }

    private:
        std::shared_ptr<PipelineExecutor> _executor;
        std::vector<std::shared_ptr<pdal::python::Array>> _inputs;
        int _loglevel = 0;
        bool _timing = false;
    };



    PYBIND11_MODULE(libpdalpython, m)
    {
        _import_array();

    py::class_<PipelineIterator>(m, "PipelineIterator")
        .def("__iter__", [](PipelineIterator &it) -> PipelineIterator& { return it; })
        .def("__next__", &PipelineIterator::executeNext)
        .def_property_readonly("log", &PipelineIterator::getLog)
        .def_property_readonly("schema", &PipelineIterator::getSchema)
        .def_property_readonly("srswkt2", &PipelineIterator::getSrsWKT2)
        .def_property_readonly("pipeline", &PipelineIterator::getPipeline)
        .def_property_readonly("metadata", &PipelineIterator::getMetadata);


    py::class_<Pipeline>(m, "Pipeline")
        .def(py::init<>())
        .def("execute", &Pipeline::execute, py::arg("allowed_dims") =py::list())
        .def("execute_streaming", &Pipeline::executeStream, "chunk_size"_a=10000, py::arg("allowed_dims") =py::list())
        .def("iterator", &Pipeline::iterator, "chunk_size"_a=10000, "prefetch"_a=0, py::arg("allowed_dims") =py::list())
        .def_property("inputs", nullptr, &Pipeline::setInputs)
        .def_property("loglevel", &Pipeline::getLoglevel, &Pipeline::setLogLevel)
        .def_property("timing", &Pipeline::getTiming, &Pipeline::setTiming)
        .def_property_readonly("log", &Pipeline::getLog)
        .def_property_readonly("schema", &Pipeline::getSchema)
        .def_property_readonly("srswkt2", &Pipeline::getSrsWKT2)
        .def_property_readonly("pipeline", &Pipeline::getPipeline)
        .def_property_readonly("quickinfo", &Pipeline::getQuickInfo)
        .def_property_readonly("metadata", &Pipeline::getMetadata)
        .def_property_readonly("arrays", &Pipeline::getArrays)
        .def_property_readonly("meshes", &Pipeline::getMeshes)
        .def_property_readonly("_has_inputs", &Pipeline::hasInputs)
        .def("_copy_inputs", &Pipeline::copyInputs)
        .def("toJSON", &Pipeline::getJson)
        .def("_del_executor", &Pipeline::delExecutor);
    m.def("getInfo", &getInfo);
    m.def("getDrivers", &getDrivers);
    m.def("getOptions", &getOptions);
    m.def("getDimensions", &getDimensions);
    m.def("infer_reader_driver", &getReaderDriver);
    m.def("infer_writer_driver", &getWriterDriver);

    if (pdal::Config::versionMajor() < 2)
        throw pybind11::import_error("PDAL version must be >= 2.7");

    if (pdal::Config::versionMajor() == 2 && pdal::Config::versionMinor() < 7)
        throw pybind11::import_error("PDAL version must be >= 2.7");
    };

}; // namespace pdal
