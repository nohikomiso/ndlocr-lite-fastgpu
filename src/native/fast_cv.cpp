#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>

extern "C" {

void fast_rotate_90_ccw(const uint8_t* src, int h, int w, int c, uint8_t* dst) {
    cv::Mat src_mat(h, w, CV_8UC(c), const_cast<uint8_t*>(src));
    cv::Mat dst_mat(w, h, CV_8UC(c), dst);
    cv::rotate(src_mat, dst_mat, cv::ROTATE_90_COUNTERCLOCKWISE);
}

void fast_resize_bilinear(const uint8_t* src, int h, int w, int c, uint8_t* dst, int dst_w, int dst_h) {
    cv::Mat src_mat(h, w, CV_8UC(c), const_cast<uint8_t*>(src));
    cv::Mat dst_mat(dst_h, dst_w, CV_8UC(c), dst);
    cv::resize(src_mat, dst_mat, cv::Size(dst_w, dst_h), 0, 0, cv::INTER_LINEAR);
}

}
