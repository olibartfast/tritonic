#pragma once

#include "neuriplo/tasks/core/bounding_box.hpp"
#include "neuriplo/tasks/core/image_matrix.hpp"
#include "neuriplo/tasks/core/vision/image.hpp"

#include <cstring>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <stdexcept>

namespace tritonic::core::opencv {

inline neuriplo_tasks::vision::PixelType PixelTypeFromCvDepth(int depth) {
    switch (depth) {
        case CV_8U:
            return neuriplo_tasks::vision::PixelType::UInt8;
        case CV_32F:
            return neuriplo_tasks::vision::PixelType::Float32;
        case CV_32S:
            return neuriplo_tasks::vision::PixelType::Int32;
        default:
            throw std::invalid_argument("OpenCV interop supports only CV_8U, CV_32F, and CV_32S");
    }
}

inline int CvDepthFromPixelType(neuriplo_tasks::vision::PixelType pixel_type) {
    switch (pixel_type) {
        case neuriplo_tasks::vision::PixelType::UInt8:
            return CV_8U;
        case neuriplo_tasks::vision::PixelType::Float32:
            return CV_32F;
        case neuriplo_tasks::vision::PixelType::Int32:
            return CV_32S;
    }
    throw std::invalid_argument("Unsupported vision pixel type");
}

inline neuriplo_tasks::vision::ImageView toImageView(const cv::Mat& mat) {
    if (!mat.isContinuous()) {
        throw std::invalid_argument("Cannot wrap a non-contiguous cv::Mat as ImageView");
    }
    return neuriplo_tasks::vision::ImageView(mat.data, mat.cols, mat.rows, mat.channels(),
                                             PixelTypeFromCvDepth(mat.depth()));
}

inline neuriplo_tasks::vision::Image copyFromCvMat(const cv::Mat& mat) {
    neuriplo_tasks::vision::Image image(mat.cols, mat.rows, mat.channels(),
                                        PixelTypeFromCvDepth(mat.depth()));
    const std::size_t row_bytes = image.stride();
    for (int row = 0; row < mat.rows; ++row) {
        std::memcpy(image.raw() + static_cast<std::size_t>(row) * row_bytes, mat.ptr(row),
                    row_bytes);
    }
    return image;
}

inline cv::Mat toCvMat(const neuriplo_tasks::vision::ImageView& image) {
    cv::Mat mat(image.height(), image.width(),
                CV_MAKETYPE(CvDepthFromPixelType(image.pixelType()), image.channels()));
    std::memcpy(mat.data, image.raw(), image.sizeBytes());
    return mat;
}

inline cv::Mat toCvMat(const neuriplo_tasks::ImageMatrix& matrix) {
    return toCvMat(neuriplo_tasks::toImage(matrix).view());
}

inline cv::Rect toCvRect(const neuriplo_tasks::vision::Rect& rect) {
    return cv::Rect(rect.x, rect.y, rect.width, rect.height);
}

inline neuriplo_tasks::vision::Rect fromCvRect(const cv::Rect& rect) {
    return neuriplo_tasks::vision::Rect(rect.x, rect.y, rect.width, rect.height);
}

inline cv::Size toCvSize(const neuriplo_tasks::vision::Size& size) {
    return cv::Size(size.width, size.height);
}

inline neuriplo_tasks::vision::Size fromCvSize(const cv::Size& size) {
    return neuriplo_tasks::vision::Size(size.width, size.height);
}

}  // namespace tritonic::core::opencv
