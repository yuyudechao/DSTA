// Compile a Liberty Boolean expression once per cell. A pin with no propagated
// case value is unknown. Only a proven false condition disables an arc.
#pragma once
struct Condition {
    enum Token {False=-10, True, Unknown, Not, And, Xor, Or};
    vector<int> code;
    struct Parser {
        string_view text;
        const unordered_map<string,int>& pins;
        vector<int>& code;
        size_t pos=0;
        char peek() {
            while(pos<text.size() && isspace(static_cast<unsigned char>(text[pos]))) ++pos;
            return pos==text.size()?0:text[pos];
        }
        bool take(char ch) { if(peek()!=ch) return false; ++pos; return true; }
        void atom() {
            if(take('!') || take('~')) { atom();code.push_back(Not);return; }
            if(take('(')) { expression();if(!take(')')) throw runtime_error("Unclosed Liberty when"); }
            else {
                peek();auto begin=pos;
                while(pos<text.size() && (isalnum(static_cast<unsigned char>(text[pos])) ||
                      string_view("_.$[]/").find(text[pos])!=string_view::npos)) ++pos;
                if(begin==pos) throw runtime_error("Unsupported Liberty when: "+string(text));
                string name(text.substr(begin,pos-begin));auto it=pins.find(name);
                code.push_back(name=="0"?False:name=="1"?True:it==pins.end()?Unknown:it->second);
            }
            while(take('\'')) code.push_back(Not);
        }
        void product() {
            parity();
            for(char ch=peek();ch && ch!=')' && ch!='+' && ch!='|';ch=peek()) {
                if(ch=='&' || ch=='*') ++pos;
                parity();code.push_back(And);
            }
        }
        void parity() {atom();while(take('^')) {atom();code.push_back(Xor);}}
        void expression() {product();while(take('+') || take('|')) {product();code.push_back(Or);}}
    };
    Condition(const string& expr,const unordered_map<string,int>& pins) {
        Parser parser{expr,pins,code};parser.expression();
        if(parser.peek()) throw runtime_error("Unsupported Liberty when: "+expr);
    }
    template<class Get> int evaluate(Get pin) const {
        vector<int> values;values.reserve(code.size());
        for(int op:code) {
            if(op>=0 || op<=Unknown) values.push_back(op>=0?pin(op):op==True?1:op==False?0:-1);
            else if(op==Not) {int& a=values.back();if(a>=0) a=1-a;}
            else {
                int b=values.back();values.pop_back();int& a=values.back();
                if(op==And) a=a==0||b==0?0:a==1&&b==1?1:-1;
                else if(op==Or) a=a==1||b==1?1:a==0&&b==0?0:-1;
                else a=a<0||b<0?-1:a^b;
            }
        }
        return values.back();
    }
};
