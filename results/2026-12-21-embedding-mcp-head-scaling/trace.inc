    if (request.want_layers() && request.n_tokens <= 32 && std::getenv("GEMMA_CPU_TRACE_DIR")) {
        const std::string label = ggml_get_name(tensor);
        const auto dash = label.find_last_of('-');
        if (dash != std::string::npos) {
            const std::string prefix = label.substr(0, dash);
            const int l = std::atoi(label.substr(dash+1).c_str());
            if ((l == 0 || l == 7 || l == 8 || l == 23) && tensor->type == GGML_TYPE_F32 &&
                    (prefix == "Qcur" || prefix == "Kcur" || prefix == "Vcur" ||
                     prefix == "Qcur_pos" || prefix == "Kcur_pos" || prefix == "Vcur_normed" ||
                     prefix == "kq" || prefix == "kq_soft_max" || prefix == "kqv" ||
                     prefix == "kqv_out" || prefix == "attn_norm" || prefix == "attn_post_norm" ||
                     prefix == "attn_out" || prefix == "ffn_norm" || prefix == "ffn_up" ||
                     prefix == "ffn_gate" || prefix == "ffn_out" || prefix == "pe_in" || prefix == "l_out")) {
                if (ask) return true;
                auto emit = [&](const ggml_tensor * t, const std::string & name) {
                    const std::string file = std::string(std::getenv("GEMMA_CPU_TRACE_DIR")) + "/" +
                            std::to_string(request.n_tokens) + "-" + std::to_string(request.options->pool.start)
                            + "-" + name;
                    FILE * out = std::fopen(file.c_str(), "wb");
                    if (!out) std::abort();
                    std::fwrite(t->ne, sizeof(int64_t), 4, out);
                    for (int i2=0; i2<t->ne[2]; ++i2) for (int i1=0; i1<t->ne[1]; ++i1) {
                        const auto * p = static_cast<const char *>(t->data) + i2*t->nb[2] + i1*t->nb[1];
                        std::fwrite(p, sizeof(float), t->ne[0], out);
                    }
                    std::fclose(out);
                };
                emit(tensor,label);
                if (prefix == "kq_soft_max") emit(tensor->src[1],"mask-"+std::to_string(l));
                if (prefix != "kq_soft_max" && prefix != "l_out") return true;
            }
        }
    }
