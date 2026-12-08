#include <catboost/libs/model/model.h>
#include <catboost/libs/model/model_export/model_exporter.h>
#include <util/stream/file.h>
#include <util/stream/output.h>

int main(int argc, char** argv) {
    if (argc != 4) {
        return 2;
    }
    TFullModel model;
    TIFStream in(argv[1]);
    model.Load(&in);
    NCB::ExportModel(model, argv[2], EModelType::Onnx, argv[3]);
}
