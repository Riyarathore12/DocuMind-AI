from engine import chunks,search,summarize,entities,extract

def test():
    r=chunks({'a.txt':[(1,'Python machine learning models. Training data improves model performance.')], 'b.txt':[(1,'Bananas and apples are fruit.')]})
    assert search(r,'machine learning')[0][0][0]=='a.txt'
    assert not search(r,'zzzzunknown')
    assert ('Email','a@example.com') in entities('Contact a@example.com')
    assert summarize(r[0][2])
    assert extract('a.txt',b'hello')==[(1,'hello')]
if __name__=='__main__':test();print('Core smoke tests passed')
