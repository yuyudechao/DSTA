// Remove comments and power/CCS groups before Python parses the NLDM tables.
// Quoted strings, escaped characters, and nested groups are opaque to the filter.
#include <cctype>
#include <cstring>
#include <string_view>

using View = std::string_view;
static size_t literal(View text, size_t pos) {
    for (size_t i=pos+1; i<text.size(); ++i) {
        if (text[i]=='\\') { ++i; continue; }
        if (text[i]=='"') return i+1;
    }
    return text.size();
}
static size_t comment(View t,size_t i) {
    if (t.substr(i,2)=="/*") {
        size_t j=t.find("*/",i+2);
        return j==View::npos?t.size():j+2;
    }
    if (t.substr(i,2)=="//") {
        size_t j=t.find('\n',i+2);
        return j==View::npos?t.size():j;
    }
    return i;
}
static size_t balanced(View t,size_t i,char left,char right) {
    int depth=0;
    for (;i<t.size();++i) {
        if (t[i]=='"') { i=literal(t,i)-1; continue; }
        if (t[i]=='/') {
            size_t j=comment(t,i);
            if (j>i) { i=j-1; continue; }
        }
        if (t[i]==left) ++depth;
        if (t[i]==right && --depth==0) return i+1;
    }
    return View::npos;
}
static void spaces(View t,size_t& i) {
    while (i<t.size() && std::isspace(static_cast<unsigned char>(t[i]))) ++i;
}
static bool skip_group(View key) {
    return key=="internal_power" || key=="leakage_power" || key=="pg_pin" ||
        key=="ccsn_first_stage" || key=="ccsn_last_stage" ||
        key=="output_current_rise" || key=="output_current_fall";
}
extern "C" size_t prune(const char* data,size_t n,char* out) {
    View t(data,n);
    size_t saved=0, start=0, i=0;
    auto discard=[&](size_t a,size_t b) {
        std::memcpy(out+saved,data+start,a-start);
        saved+=a-start;
        out[saved++]=' ';
        start=b;
    };
    while (i<n) {
        if (t[i]=='"') { i=literal(t,i); continue; }
        if (t[i]=='/') {
            size_t j=comment(t,i);
            if (j>i) { discard(i,j); i=j; continue; }
        }
        if (!std::isalnum(static_cast<unsigned char>(t[i])) && t[i]!='_') { ++i; continue; }
        size_t begin=i++;
        while (i<n && (std::isalnum(static_cast<unsigned char>(t[i])) || t[i]=='_')) ++i;
        if (!skip_group(t.substr(begin,i-begin))) continue;
        size_t j=i;
        spaces(t,j);
        if (j>=n || t[j]!='(') continue;
        j=balanced(t,j,'(',')');
        if (j==View::npos) continue;
        spaces(t,j);
        if (j>=n || t[j]!='{') continue;
        j=balanced(t,j,'{','}');
        if (j==View::npos) continue;
        discard(begin,j);
        i=j;
    }
    std::memcpy(out+saved,data+start,n-start);
    return saved+n-start;
}
