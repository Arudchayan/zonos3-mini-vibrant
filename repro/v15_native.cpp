#include "zonos3-tokenizer.h"
#include <iostream>
#include <string>
int main(int argc,char**argv){
    zonos3_tokenizer t;
    std::string data, spec, err, prompt;
    std::getline(std::cin,data);
    std::getline(std::cin,spec);
    if(!zonos3_tokenizer_load(t,data,4,2,3,err) ||
       !zonos3_tokenizer_set_spec(t,spec,8196,std::stoi(argv[1]),err)){
        std::cerr<<err;return 1;
    }
    while(std::getline(std::cin,prompt)){
        std::vector<int32_t> ids;
        if(!zonos3_text_ids(t,prompt,ids,err)){std::cerr<<err;return 1;}
        for(auto x:ids)std::cout<<x<<" ";
        std::cout<<"\n";
    }
}
